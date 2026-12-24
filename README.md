# tinyasr-cli

Command-line speech recognition with [tinyasr](https://github.com/dkaraush/tinyasr): small on-device Zipformer2
models (30-47 MB per language group), CPU only, with punctuation, word timestamps and paragraphs. With
tinylid, tinyasr's language identification, it also tells which language is spoken.

One executable for Windows x64. Silero VAD and the `tinypar` paragraph model are built in; the only other file it
needs is a recognizer model (`.tzf`), and `tinylid.bin` to detect a language: both, unzipped, are at
[huggingface.co/LifeAi-dev/tinyasr](https://huggingface.co/LifeAi-dev/tinyasr).

## Transcribe a file

```
tinyasr-cli transcribe --model he.tzf recording.wav
tinyasr-cli transcribe --model en-ru-uk.tzf --lang en --format srt talk.wav > talk.srt
tinyasr-cli langs --model fr-de.tzf
```

| Option | Default | |
|---|---|---|
| `--model FILE` | (required) | the recognizer, `.tzf` uncompressed |
| `--lang CODES` | all of the model's | comma-separated; with several the recognizer picks per sentence |
| `--beam N` | 4 | 1 is greedy, fastest |
| `--threads N` | 4, or fewer cores | more than 4 is rarely faster |
| `--no-para` | paragraphs on | no line / paragraph breaks |
| `--terms A,B` | none | comma-separated words and names to prefer (context biasing; since 1.3.0) |
| `--terms-score S` | 1.3 | how strongly the terms are preferred |
| `--format` | `txt` | `txt`, `json` (words with times) or `srt` |

Input: WAV, 16 kHz, 16-bit PCM or 32-bit float (channels are mixed to mono). Anything else:
`ffmpeg -i IN -ar 16000 -ac 1 OUT.wav`.

## Detect the language

```
tinyasr-cli detect --model tinylid.bin recording.wav
tinyasr-cli detect --model tinylid.bin --lang he,en recording.wav
```

Prints the most likely languages, best first, one per line with its probability (`he 0.966`). Only the first 30 s are
heard. `--lang` limits the answer to those languages: one left out counts as a close language that is listed (Ukrainian
as Russian), else as `other`. A short list is more accurate than all of tinylid's 59 languages.

## Serve a host program

`tinyasr-cli serve` reads requests on stdin and writes events on stdout, one JSON object per line. A request that
carries audio has `"samples": N` and is followed by exactly N little-endian 32-bit floats (16 kHz mono, [-1, 1]).
Logs, if any, go to stderr. The process ends when stdin closes.

| Request | Reply |
|---|---|
| `{"op":"hello"}` | `{"ev":"hello","protocol":1,"version":"1.3.1","tinyasr":9}` |
| `{"op":"load","name":"he","path":PATH,"threads":4,"para":true}` | `{"ev":"loaded","name":"he","langs":[...],"chunk_ms":320,"threads":4}` |
| `{"op":"unload","name":"he"}` (no name: all) | `{"ev":"unloaded","name":"he"}` |
| `{"op":"start","model":"he","lang":"he","beam":4,"low_cpu":false,"terms":[...],"terms_score":2.5}` | `{"ev":"started","lang":"he"}`; a live session (a new start replaces an unfinished one) |
| `{"op":"push","samples":N}` + audio | `{"ev":"live","events":[...]}` when something changed |
| `{"op":"finish"}` | `{"ev":"finished","lang":"he","events":[...]}`: the last words |
| `{"op":"abort"}` | `{"ev":"aborted"}`: the session is dropped |
| `{"op":"file","id":7,"model":"he","lang":"he","beam":4,"terms":[...],"terms_score":2.5,"samples":N}` + audio | `{"ev":"file_ready","id":7,"lang":"he","duration":61.2}` |
| `{"op":"next","id":7}` | `{"ev":"file_words","id":7,"p":0.4,"words":[...]}`, or `{"ev":"file_done","id":7,"lang":"he"}` at the end |
| `{"op":"cancel","id":7}` | `{"ev":"file_cancelled","id":7}` |
| `{"op":"load_lid","path":PATH,"threads":4}` | `{"ev":"lid_loaded","langs":[...],"threads":4}`: `tinylid.bin`, for `detect` (since 1.1.0; `threads` since 1.2.0, optional, as for `load`: the same results, faster on longer audio) |
| `{"op":"unload_lid"}` | `{"ev":"lid_unloaded"}` |
| `{"op":"detect","id":3,"lang":"he,en","samples":N}` + audio | `{"ev":"detected","id":3,"langs":[{"lang":"he","p":0.93},{"lang":"other","p":0.05},...]}`, best first |
| `{"op":"quit"}` | the process ends |

Several models can be loaded at once, each under its own name. A file is decoded one piece per `next`, so a host
that does not ask (it is busy with a dictation, or the user paused) costs no CPU. A new file replaces an unfinished
one, which is reported cancelled.

`terms` (since 1.3.0, optional): words and names the recognizer should prefer when it hears something close, for the
live session or the file it starts. tinyasr keeps the first 64, leaving out a term the model writes as one piece or as
more than 12 pieces. `terms_score` (optional): how strongly; 1.3 when left out. Higher catches more of the terms, and
more often writes one that was not said. In a live session the terms act when a sentence is decoded again with its
whole context.

Any failure is `{"ev":"error","op":...,"message":...}` (a file's also carries its `id`). Live sessions and files run
on separate threads, and language checks on a third, so dictation never waits for a file. `detect` hears the first 30
s of the audio it is given, silence included: give it speech, joined, for the best answer. A word is
`{"text","start","end"}` (seconds) plus `"join":true` when it is written without a space before it. Live events are
tinyasr's own:

- `{"type":"commit","words":[...]}`: final words, appended.
- `{"type":"partial","open":[...],"tail":[...]}`: the words not final yet; replaces the previous partial.
- `{"type":"replace","words":[...]}`: at finish, with paragraphs on: all the session's words, formatted.
- `{"type":"language","lang":"uk"}`: with several languages, the recognizer switched.
- `{"type":"eou","at":3.1,"p":0.93}`: the end-of-turn head at a pause.

## Build

```
cargo build --release
```

Windows, toolchain `stable-x86_64-pc-windows-gnu` (needs no Visual Studio). Every tag `v*` builds a release on GitHub
Actions: `tinyasr-cli-windows-x64.zip`, and since 1.3.1 `tinyasr-cli-linux-x64.tar.gz` and
`tinyasr-cli-linux-arm64.tar.gz` (built on Ubuntu 22.04, `cargo build --release` there too), each with the executable,
the licences and links to the exact source it was built from.

## Licence

GNU General Public License v3.0 or later (`COPYING`), as is tinyasr, whose code and model files this program uses.

- [tinyasr](https://github.com/dkaraush/tinyasr) by dkaraush, GPL-3.0-or-later; built from our copy,
  [start-life/tinyasr](https://github.com/start-life/tinyasr), at the commit pinned in `Cargo.toml`.
  `assets/tinypar.tpar` is tinyasr's paragraph model at that commit, uncompressed.
  Language identification (tinylid, `tinyasr::lid`) is part of it since tinyasr fe093cb; until version 1.1.0 it was
  built from [start-life/tinylid](https://github.com/start-life/tinylid), a copy of the archived
  [dkaraush/tinylid](https://github.com/dkaraush/tinylid).
- [Silero VAD](https://github.com/snakers4/silero-vad), MIT (`assets/SILERO_VAD_LICENSE.txt`); `assets/silero_vad.onnx`
  is the file tinyasr ships.
