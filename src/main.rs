//! tinyasr-cli: speech recognition with tinyasr from the command line.
//!
//!     tinyasr-cli transcribe --model he.tzf [--lang he] [--beam 4] [--threads N] [--no-para] [--format txt|json|srt] input.wav
//!     tinyasr-cli langs --model he.tzf
//!     tinyasr-cli detect --model tinylid.bin [--lang he,en] input.wav
//!     tinyasr-cli serve
//!     tinyasr-cli --version
//!
//! `serve` runs recognition for a host program over stdin / stdout; README.md describes the protocol.
//! Silero VAD and the tinypar paragraph model are built into the executable: a model file is all it needs.
//! Which language is spoken is tinylid's to say, a model file of its own.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::exit;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;

use serde_json::{Value, json};
use tinyasr::{DEFAULT_BEAM, Event, Files, Models, Options, SAMPLE_RATE, Session, Transcription, Word};
use tinyasr::lid::Mode;

const VAD: &[u8] = include_bytes!("../assets/silero_vad.onnx");
const PARA: &[u8] = include_bytes!("../assets/tinypar.tpar");
/// Version of the serve protocol (README.md): a host checks it in the reply to "hello".
const PROTOCOL: u32 = 1;
const VERSION: &str = env!("CARGO_PKG_VERSION");

const USAGE: &str = "usage:
  tinyasr-cli transcribe --model FILE.tzf [--lang CODES] [--beam N] [--threads N] [--no-para] [--terms A,B] [--terms-score S] [--format txt|json|srt] INPUT.wav
  tinyasr-cli langs --model FILE.tzf
  tinyasr-cli detect --model tinylid.bin [--lang CODES] [--threads N] INPUT.wav
  tinyasr-cli serve
  tinyasr-cli --version

INPUT.wav: 16 kHz, 16-bit PCM or 32-bit float, any number of channels (mixed to mono).
--lang: comma-separated codes of the model's languages (default: all of them; the recognizer picks, and detect
chooses among them).";

/// Four threads, or the machine's cores if fewer: past four the steps wait on the slowest core and get no faster.
fn default_threads() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get()).min(4)
}

fn load(path: &str, threads: usize, para: bool) -> Result<Models, String> {
    let asr = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut m = Models::load(Files { asr: &asr, vad: VAD }).map_err(|e| format!("{path}: {e}"))?;
    if para {
        m.set_para(Some(PARA)).map_err(|e| format!("tinypar: {e}"))?;
    }
    m.set_threads(threads);
    Ok(m)
}

fn load_lid(path: &str, threads: usize) -> Result<tinyasr::lid::Model, String> {
    let file = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut m = tinyasr::lid::Model::from_bytes(&file).map_err(|e| format!("{path}: {e}"))?;
    m.set_threads(threads); // the same results on any number: only faster on longer audio
    Ok(m)
}

/// The languages heard in the first 30 s of `pcm`, most likely first. With `langs`, only those and "other": a
/// language left out counts as a close one that is listed (Ukrainian as Russian), else as "other".
fn detect(lid: &tinyasr::lid::Model, pcm: &[f32], langs: &str) -> Vec<(String, f32)> {
    let probs = lid.restrict(&lid.predict_parallel(pcm, Mode::Fast), &codes(langs));
    let top = lid.top(&probs, probs.len());
    top.into_iter().filter(|&(_, p)| p > 0.0).map(|(l, p)| (l.to_string(), p)).collect()
}

fn codes(langs: &str) -> Vec<&str> {
    langs.split(',').map(str::trim).filter(|s| !s.is_empty()).collect()
}

fn word_json(w: &Word) -> Value {
    let mut o = json!({"text": w.text, "start": w.start, "end": w.end});
    if w.join {
        o["join"] = json!(true);
    }
    o
}

fn words_json(ws: &[Word]) -> Value {
    Value::Array(ws.iter().map(word_json).collect())
}

fn event_json(e: &Event) -> Value {
    match e {
        Event::Commit(w) => json!({"type": "commit", "words": words_json(w)}),
        Event::Replace(w) => json!({"type": "replace", "words": words_json(w)}),
        Event::Partial { open, tail } => json!({"type": "partial", "open": words_json(open), "tail": words_json(tail)}),
        Event::Language(l) => json!({"type": "language", "lang": l}),
        Event::Eou { at, p } => json!({"type": "eou", "at": at, "p": p}),
    }
}

/// The words as text: a space between words, none before a joined one (a syllable, a character, a line break).
fn text_of(ws: &[Word]) -> String {
    let mut s = String::new();
    for w in ws {
        if !s.is_empty() && !w.join && !s.ends_with('\n') {
            s.push(' ');
        }
        s.push_str(&w.text);
    }
    s
}

// ---- command line ----

fn read_wav(path: &str) -> Result<Vec<f32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(format!("{path}: not a WAV file"));
    }
    let (mut fmt, mut data): (Option<&[u8]>, Option<&[u8]>) = (None, None);
    let mut i = 12;
    while i + 8 <= b.len() {
        let n = u32::from_le_bytes([b[i + 4], b[i + 5], b[i + 6], b[i + 7]]) as usize;
        let body = &b[i + 8..(i + 8).saturating_add(n).min(b.len())];
        match &b[i..i + 4] {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        i = i.saturating_add(8 + n + (n & 1));
    }
    let (Some(fmt), Some(data)) = (fmt, data) else { return Err(format!("{path}: no fmt or data chunk")) };
    if fmt.len() < 16 {
        return Err(format!("{path}: bad fmt chunk"));
    }
    let mut tag = u16::from_le_bytes([fmt[0], fmt[1]]);
    let channels = u16::from_le_bytes([fmt[2], fmt[3]]) as usize;
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
    if tag == 0xFFFE && fmt.len() >= 26 {
        tag = u16::from_le_bytes([fmt[24], fmt[25]]); // WAVE_FORMAT_EXTENSIBLE: the sub-format's tag
    }
    if rate != SAMPLE_RATE {
        return Err(format!("{path}: {rate} Hz; convert it first: ffmpeg -i IN -ar 16000 -ac 1 OUT.wav"));
    }
    if channels == 0 {
        return Err(format!("{path}: no channels"));
    }
    let samples: Vec<f32> = match (tag, bits) {
        (1, 16) => data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
        (3, 32) => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        _ => return Err(format!("{path}: only 16-bit PCM or 32-bit float WAV is read")),
    };
    Ok(samples.chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect())
}

fn srt_time(s: f32) -> String {
    let ms = (s.max(0.0) * 1000.0).round() as u64;
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

/// Subtitles: a cue ends at the end of a sentence, at a line break, or past 80 characters.
fn srt(ws: &[Word]) -> String {
    let mut out = String::new();
    let mut cue: Vec<Word> = Vec::new();
    let mut n = 0;
    let mut flush = |cue: &mut Vec<Word>, out: &mut String| {
        if let (Some(a), Some(b)) = (cue.first(), cue.last()) {
            n += 1;
            out.push_str(&format!("{n}\n{} --> {}\n{}\n\n", srt_time(a.start), srt_time(b.end), text_of(cue)));
        }
        cue.clear();
    };
    for w in ws {
        if w.text.trim().is_empty() {
            flush(&mut cue, &mut out); // tinypar's "\n" / "\n\n"
            continue;
        }
        cue.push(w.clone());
        let end = w.text.ends_with(['.', '?', '!', '…', '。', '？', '！']);
        if end || text_of(&cue).chars().count() > 80 {
            flush(&mut cue, &mut out);
        }
    }
    flush(&mut cue, &mut out);
    out
}

struct Args {
    model: Option<String>,
    lang: String,
    beam: usize,
    threads: usize,
    para: bool,
    format: String,
    input: Option<String>,
    terms: Vec<String>,
    score: f32,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        model: None,
        lang: String::new(),
        beam: DEFAULT_BEAM,
        threads: default_threads(),
        para: true,
        format: "txt".into(),
        input: None,
        terms: Vec::new(),
        score: 0.0,
    };
    let mut it = args.iter();
    while let Some(x) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{x} needs a value"));
        match x.as_str() {
            "--model" => a.model = Some(value()?),
            "--lang" => a.lang = value()?,
            "--beam" => a.beam = value()?.parse().map_err(|_| "--beam: a number")?,
            "--threads" => a.threads = value()?.parse().map_err(|_| "--threads: a number")?,
            "--format" => a.format = value()?,
            "--no-para" => a.para = false,
            "--terms" => a.terms = value()?.split(',').map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect(),
            "--terms-score" => a.score = value()?.parse().map_err(|_| "--terms-score: a number")?,
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s => a.input = Some(s.into()),
        }
    }
    Ok(a)
}

fn transcribe(a: Args) -> Result<(), String> {
    let model = a.model.ok_or("--model is required")?;
    let input = a.input.ok_or("no input file")?;
    let audio = read_wav(&input)?;
    let m = load(&model, a.threads, a.para)?;
    let mut t = Transcription::new(&m, &codes(&a.lang), a.beam);
    set_terms(&a.terms, a.score, |p, s| t.set_context_phrases(p, s));
    let dur = (audio.len() as f32 / SAMPLE_RATE as f32).max(1e-6);
    let (mut words, mut fed) = (Vec::new(), 0);
    while let Some(piece) = next_piece(&mut t, &audio, &mut fed) {
        words.extend(piece);
        let done = words.last().map_or(0.0, |w: &Word| w.end / dur).min(1.0);
        eprint!("\r{:3.0}%", 100.0 * done);
    }
    eprintln!();
    let out = match a.format.as_str() {
        "txt" => text_of(&words) + "\n",
        "json" => json!({"lang": t.lang(), "words": words_json(&words)}).to_string() + "\n",
        "srt" => srt(&words),
        f => return Err(format!("unknown format {f} (txt, json, srt)")),
    };
    io::stdout().write_all(out.as_bytes()).map_err(|e| e.to_string())
}

/// The file's next piece of words, fed to the recognizer 30 s at a time as it runs out: it keeps
/// a window of the recording, not a second copy of all of it.
fn next_piece(t: &mut Transcription, pcm: &[f32], fed: &mut usize) -> Option<Vec<Word>> {
    loop {
        if let Some(ws) = t.next() {
            return Some(ws);
        }
        if *fed >= pcm.len() {
            return None;
        }
        let to = (*fed + 30 * SAMPLE_RATE as usize).min(pcm.len());
        t.push(&pcm[*fed..to]);
        *fed = to;
        if to == pcm.len() {
            t.finish();
        }
    }
}

/// Words and names to write the way they are given (context biasing): nothing for none.
fn set_terms(terms: &[String], score: f32, set: impl FnOnce(&[&str], f32)) {
    if !terms.is_empty() {
        let t: Vec<&str> = terms.iter().map(String::as_str).collect();
        set(&t, score);
    }
}

fn terms_of(req: &Value) -> Vec<String> {
    req["terms"].as_array().map_or_else(Vec::new, |a| {
        a.iter().filter_map(Value::as_str).map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect()
    })
}

fn langs(a: Args) -> Result<(), String> {
    let m = load(&a.model.ok_or("--model is required")?, 1, false)?;
    println!("{}", m.langs().join(","));
    Ok(())
}

fn detect_file(a: Args) -> Result<(), String> {
    let lid = load_lid(&a.model.ok_or("--model is required")?, a.threads)?;
    let audio = read_wav(&a.input.ok_or("no input file")?)?;
    for (lang, p) in detect(&lid, &audio, &a.lang).iter().take(5) {
        println!("{lang} {p:.3}");
    }
    Ok(())
}

// ---- serve ----

/// One JSON line to the host; the host gone (stdout closed) ends the process.
fn send(v: Value) {
    let mut o = io::stdout().lock();
    if writeln!(o, "{v}").and_then(|_| o.flush()).is_err() {
        exit(0);
    }
}

fn error(op: &str, message: impl std::fmt::Display) {
    send(json!({"ev": "error", "op": op, "message": message.to_string()}));
}

enum Live {
    Start { models: Arc<Models>, lang: String, beam: usize, low_cpu: bool, terms: Vec<String>, score: f32 },
    Push(Vec<f32>),
    Finish,
    Abort,
}

/// Live sessions, one at a time, on their own thread: a push never waits for a file, nor a file for a push.
fn live_worker(rx: Receiver<Live>) {
    let mut next = None;
    loop {
        let cmd = match next.take() {
            Some(c) => c,
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => return,
            },
        };
        let Live::Start { models, lang, beam, low_cpu, terms, score } = cmd else {
            match cmd {
                Live::Finish => send(json!({"ev": "finished", "events": []})), // nothing to finish
                Live::Abort => send(json!({"ev": "aborted"})),
                _ => {} // audio for no session
            }
            continue;
        };
        let mut s = Session::new(&models, &codes(&lang), Options { beam: beam.max(1), low_cpu, ..Default::default() });
        set_terms(&terms, score, |p, sc| s.set_context_phrases(p, sc));
        send(json!({"ev": "started", "lang": s.lang()}));
        loop {
            match rx.recv() {
                Ok(Live::Push(pcm)) => {
                    let ev = s.push(&pcm);
                    if !ev.is_empty() {
                        send(json!({"ev": "live", "events": ev.iter().map(event_json).collect::<Vec<_>>()}));
                    }
                }
                Ok(Live::Finish) => {
                    let ev: Vec<Value> = s.finish().iter().map(event_json).collect();
                    send(json!({"ev": "finished", "lang": s.lang(), "events": ev}));
                    break;
                }
                Ok(Live::Abort) => {
                    send(json!({"ev": "aborted"}));
                    break;
                }
                Ok(start @ Live::Start { .. }) => {
                    next = Some(start); // a new session replaces this one, unfinished
                    break;
                }
                Err(_) => return,
            }
        }
    }
}

struct FileJob {
    id: u64,
    models: Arc<Models>,
    lang: String,
    beam: usize,
    pcm: Vec<f32>,
    terms: Vec<String>,
    score: f32,
}

enum FileCmd {
    New(FileJob),
    Next(u64),
    Cancel(u64),
}

/// One file at a time, a piece per "next": the host asks for each, so a file it holds back costs nothing.
fn file_worker(rx: Receiver<FileCmd>) {
    let mut pending = None;
    loop {
        let cmd = match pending.take() {
            Some(c) => c,
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => return,
            },
        };
        let job = match cmd {
            FileCmd::New(job) => job,
            FileCmd::Next(id) => {
                send(json!({"ev": "error", "op": "next", "id": id, "message": "no such file"}));
                continue;
            }
            FileCmd::Cancel(id) => {
                send(json!({"ev": "file_cancelled", "id": id}));
                continue;
            }
        };
        let FileJob { id, models, lang, beam, pcm, terms, score } = job;
        let mut t = Transcription::new(&models, &codes(&lang), beam);
        set_terms(&terms, score, |p, s| t.set_context_phrases(p, s));
        let secs = pcm.len() as f32 / SAMPLE_RATE as f32;
        let dur = secs.max(1e-6);
        let mut fed = 0;
        send(json!({"ev": "file_ready", "id": id, "lang": t.lang(), "duration": secs}));
        // Progress is where the words given out end: with tinypar, position() runs ahead by the pieces it reads ahead.
        let mut p = 0.0f32;
        loop {
            match rx.recv() {
                Ok(FileCmd::Next(n)) if n == id => match next_piece(&mut t, &pcm, &mut fed) {
                    Some(ws) => {
                        p = ws.iter().map(|w| w.end / dur).fold(p, f32::max).min(1.0);
                        send(json!({"ev": "file_words", "id": id, "p": p, "words": words_json(&ws)}));
                    }
                    None => {
                        send(json!({"ev": "file_done", "id": id, "lang": t.lang()}));
                        break;
                    }
                },
                Ok(FileCmd::Next(n)) => {
                    send(json!({"ev": "error", "op": "next", "id": n, "message": "no such file"}));
                }
                Ok(FileCmd::Cancel(n)) => {
                    send(json!({"ev": "file_cancelled", "id": n}));
                    if n == id {
                        break;
                    }
                }
                Ok(new @ FileCmd::New(_)) => {
                    send(json!({"ev": "file_cancelled", "id": id})); // a new file replaces this one
                    pending = Some(new);
                    break;
                }
                Err(_) => return,
            }
        }
    }
}

struct LidJob {
    id: u64,
    lid: Arc<tinyasr::lid::Model>,
    langs: String,
    pcm: Vec<f32>,
}

/// Language checks, in order, on their own thread: a live session runs on while one is computed.
fn lid_worker(rx: Receiver<LidJob>) {
    for LidJob { id, lid, langs, pcm } in rx {
        let found: Vec<Value> = detect(&lid, &pcm, &langs).iter().map(|(l, p)| json!({"lang": l, "p": p})).collect();
        send(json!({"ev": "detected", "id": id, "langs": found}));
    }
}

/// `n` float samples (little-endian), read in pieces so a long file is not held twice as bytes.
fn read_pcm(input: &mut impl Read, n: usize) -> io::Result<Vec<f32>> {
    let mut pcm = Vec::with_capacity(n);
    let mut buf = vec![0u8; 1 << 16];
    let mut left = n * 4;
    while left > 0 {
        let k = left.min(buf.len());
        input.read_exact(&mut buf[..k])?;
        pcm.extend(buf[..k].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        left -= k;
    }
    Ok(pcm)
}

fn serve() -> ! {
    // Loaded models by name: a host may keep several (a dictation's language, a file's).
    let mut models: HashMap<String, Arc<Models>> = HashMap::new();
    let (live, rx) = mpsc::channel();
    thread::spawn(move || live_worker(rx));
    let (files, rx) = mpsc::channel();
    thread::spawn(move || file_worker(rx));
    let mut lid: Option<Arc<tinyasr::lid::Model>> = None;
    let (checks, rx) = mpsc::channel();
    thread::spawn(move || lid_worker(rx));

    let mut input = BufReader::new(io::stdin().lock());
    let mut line = String::new();
    loop {
        line.clear();
        // stdin closed: the host is gone (or let go of us), and so are we
        if !matches!(input.read_line(&mut line), Ok(n) if n > 0) {
            exit(0);
        }
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(e) => {
                error("", format!("bad request: {e}"));
                continue;
            }
        };
        let op = req["op"].as_str().unwrap_or("");
        let pcm = match req["samples"].as_u64() {
            Some(n) => match read_pcm(&mut input, n as usize) {
                Ok(p) => p,
                Err(_) => exit(0),
            },
            None => Vec::new(),
        };
        let lang = req["lang"].as_str().unwrap_or("").to_string();
        let beam = req["beam"].as_u64().map_or(DEFAULT_BEAM, |b| b as usize);
        let id = req["id"].as_u64().unwrap_or(0);
        let named = req["model"].as_str().and_then(|n| models.get(n)).cloned();
        let terms = terms_of(&req);
        let score = req["terms_score"].as_f64().map_or(0.0, |x| x as f32);
        match op {
            "hello" => send(json!({"ev": "hello", "protocol": PROTOCOL, "version": VERSION, "tinyasr": tinyasr::version()})),
            "load" => {
                let (Some(name), Some(path)) = (req["name"].as_str(), req["path"].as_str()) else {
                    error(op, "load needs a name and a path");
                    continue;
                };
                let threads = req["threads"].as_u64().map_or_else(default_threads, |n| n as usize);
                match load(path, threads, req["para"].as_bool().unwrap_or(true)) {
                    Ok(m) => {
                        let reply = json!({
                            "ev": "loaded", "name": name, "langs": m.langs(), "chunk_ms": m.chunk_ms(), "threads": threads
                        });
                        models.insert(name.to_string(), Arc::new(m));
                        send(reply);
                    }
                    Err(e) => send(json!({"ev": "error", "op": op, "name": name, "message": e})),
                }
            }
            "unload" => {
                // freed once a running session or file lets go of it
                match req["name"].as_str() {
                    Some(name) => {
                        models.remove(name);
                    }
                    None => models.clear(),
                }
                send(json!({"ev": "unloaded", "name": req["name"]}));
            }
            "start" => match named {
                Some(models) => {
                    let low_cpu = req["low_cpu"].as_bool().unwrap_or(false);
                    let _ = live.send(Live::Start { models, lang, beam, low_cpu, terms, score });
                }
                None => error(op, "no such model"),
            },
            "push" => {
                let _ = live.send(Live::Push(pcm));
            }
            "finish" => {
                let _ = live.send(Live::Finish);
            }
            "abort" => {
                let _ = live.send(Live::Abort);
            }
            "file" => match named {
                Some(models) => {
                    let _ = files.send(FileCmd::New(FileJob { id, models, lang, beam, pcm, terms, score }));
                }
                None => send(json!({"ev": "error", "op": op, "id": id, "message": "no such model"})),
            },
            "next" => {
                let _ = files.send(FileCmd::Next(id));
            }
            "cancel" => {
                let _ = files.send(FileCmd::Cancel(id));
            }
            "load_lid" => {
                let threads = req["threads"].as_u64().map_or_else(default_threads, |n| n as usize);
                match load_lid(req["path"].as_str().unwrap_or(""), threads) {
                    Ok(m) => {
                        send(json!({"ev": "lid_loaded", "langs": m.languages(), "threads": threads}));
                        lid = Some(Arc::new(m));
                    }
                    Err(e) => error(op, e),
                }
            }
            "unload_lid" => {
                lid = None;
                send(json!({"ev": "lid_unloaded"}));
            }
            "detect" => match &lid {
                Some(lid) => {
                    let _ = checks.send(LidJob { id, lid: lid.clone(), langs: lang, pcm });
                }
                None => send(json!({"ev": "error", "op": op, "id": id, "message": "no language model"})),
            },
            "quit" => exit(0),
            _ => error(op, "unknown op"),
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("serve") => serve(),
        Some("transcribe") => parse(&args[1..]).and_then(transcribe),
        Some("langs") => parse(&args[1..]).and_then(langs),
        Some("detect") => parse(&args[1..]).and_then(detect_file),
        Some("--version") => {
            println!("tinyasr-cli {VERSION} (tinyasr {}, protocol {PROTOCOL})", tinyasr::version());
            Ok(())
        }
        _ => {
            eprintln!("{USAGE}");
            exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        exit(1);
    }
}
