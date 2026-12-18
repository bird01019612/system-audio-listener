---
name: system-audio-listener
description: Lets Claude hear what the computer is playing. Records the system audio output (speaker/headphone loopback - videos, online meetings, livestreams, music, games, any app) or a microphone, then returns a timestamped transcript in whatever language is spoken, plus loudness/spectrum facts and an optional spectrogram image. Use this whenever the user wants Claude to listen to, hear, transcribe, caption, summarize, translate or identify audio playing on their computer, even if they never say "record" or "loopback" - e.g. "what is this video saying", "tell me what's playing on my computer right now", "write down the key points of this meeting", "is any sound coming out of my speakers", "what language is this song in", "listen for 30 seconds" (in any language the user writes in). Also use it to transcribe a local audio/video file or to find out which output device the sound is going to.
---

# System audio listener

Claude cannot hear the computer on its own. `scripts/listen.py` records what an output
device is playing (WASAPI loopback on Windows, the PulseAudio/PipeWire monitor on Linux),
measures it, and transcribes speech with a local Whisper model (faster-whisper). Audio and
transcripts stay on the machine; nothing is uploaded.

## Running the script

Use `uv`, which installs the dependencies into a cached environment (and fetches a
compatible Python 3.12 if needed):

```
uv run "<skill-dir>/scripts/listen.py" listen --seconds 20
```

`<skill-dir>` is the folder that holds this SKILL.md. The first run installs about 200 MB of
packages and downloads the Whisper model (`small` is about 0.5 GB), so it can take a few
minutes; tell the user, and give that first command a timeout of at least 10 minutes. Later
runs start in a few seconds.

Without uv: `pip install soundcard numpy faster-whisper pillow` (Python 3.10-3.12), then
`python "<skill-dir>/scripts/listen.py" ...`.

The report is printed to stdout and also saved as UTF-8 `report.md` and `result.json` in the
folder named on the last line. If stdout shows `?` or garbled characters (a console code page
that cannot show the language), read `report.md` instead.

## Workflow

1. **Pick a duration.** Recording is real time and starts when the command starts, so first
   say in one short line what you are about to do (for example "Listening for 20 s - press
   play if it is paused"). Then:
   - "what is playing / what is this saying" -> `--seconds 15` to `30`
   - one sentence or a short clip -> `--seconds 60 --stop-on-silence 2` (stops 2 s after the
     sound ends; leading silence is waited out)
   - a meeting or a long segment -> the length the user wants. Transcription on CPU takes
     roughly a third of the audio length with `small`, so set the tool timeout to about
     `seconds x 1.5 + 60`, and run it in the background beyond about 8 minutes.
2. **Run `listen`.** Add `--spectrogram` when the question is about the sound itself (music,
   noise, a beep, "is something wrong with my audio") rather than the words.
3. **Read the report** and act on the verdict:
   - `digital silence` -> nothing reached that output. Either nothing is playing, or the
     sound goes to another device (headphones, an HDMI monitor, a USB headset). Run
     `devices`, retry with `--device "<part of the name>"`, and if it is still silent tell the
     user rather than guessing.
   - `sound present` with a transcript -> the language is auto-detected and the transcript
     stays in the spoken language. Quote it in that language; translate or summarize only
     as the user asks, and talk to the user in their own language.
   - Lines tagged `[low confidence]` are likely Whisper hallucinations, which happen on music
     and noise (typical ones: "Thanks for watching", "please like and subscribe", "subtitles
     by ...", and the same phrases in other languages). Do not
     present them as things that were said unless the context backs them up.
   - `No speech detected` while sound is present -> music, effects or ambience. Describe it
     from the level, loudness timeline and spectrum (and the spectrogram image if you made
     one: open it with the Read tool). Say plainly that you cannot name a specific song from
     this.
   - Speaker letters only say which lines share a voice; they are not names. Map a letter to a
     name only when the audio says so (for example a self-introduction), and mention that quick
     hand-overs between speakers can be mislabelled.
4. **Answer the actual question** (summary, quote, translation, "yes, sound is coming out",
   ...). Mention the saved files only when they help.

## Commands and options

| Command | What it does |
|---|---|
| `devices` | List output devices (`*` = default) and microphones |
| `listen` | Record, measure and transcribe (the default subcommand) |
| `transcribe FILE` | Measure and transcribe an existing audio or video file |

| Option | Use |
|---|---|
| `--seconds N` | Recording length, or the maximum with `--stop-on-silence` (default 15) |
| `--stop-on-silence S` | Once sound has been heard, stop after S s of silence |
| `--device NAME` | Part of an output device name from `devices` (default: system default) |
| `--source mic` | Record a microphone instead of the speakers; only when the user asks for it |
| `--language CODE` | Force `zh`, `en`, `ja`, ... when auto-detection is wrong (short clips) |
| `--multilingual` | Re-detect the language every 30 s, for mixed-language audio |
| `--traditional-chinese` | Whisper writes Mandarin in Simplified characters; pass this when the user asks for Traditional characters |
| `--speakers` | Label each line `Speaker A`, `B`, ... (who said what). Use when the user asks who is speaking, or for meetings and group talks. Needs the `HF_TOKEN` environment variable and the model's terms accepted (see README); if it fails, the transcript still comes back without labels and the reason is printed. First use installs PyTorch (about 1 GB) |
| `--num-speakers N` | With `--speakers`, when the number of speakers is known |
| `--prompt TEXT` | Hint for names or jargon |
| `--model NAME` | `base` = faster, `large-v3-turbo` = most accurate but slower (default `small`) |
| `--whisper-device cuda` | NVIDIA GPU; needs CUDA 12 and cuDNN 9 installed, otherwise stay on CPU |
| `--no-transcribe` | Only measure the sound (fast, no model) |
| `--spectrogram` | Also save `spectrogram.png` (loudness strip + log-frequency spectrogram) |
| `--json` | Print the full result as JSON instead of the text report |
| `--out-dir DIR` | Where to save files (default: a new folder under the temp directory; the last 20 are kept) |
| `--discard-audio` | Delete the recorded WAV once it has been analysed |

## Privacy

Recordings are written to the temp folder only. Record the microphone only when the user
asks for it. When the user does not want the audio kept, use `--discard-audio`. Do not send
audio or transcripts anywhere the user has not asked for.

## Platform notes

- **Windows**: works out of the box (WASAPI loopback). Sound sent to an exclusive-mode app or
  a muted endpoint may record as silence.
- **Linux**: works with PulseAudio or PipeWire (pipewire-pulse); the monitor source is used.
- **macOS**: there is no built-in loopback. Install a virtual device such as BlackHole, route
  the output to it (a Multi-Output Device in Audio MIDI Setup keeps the speakers working),
  then run `listen --source mic --device BlackHole`.
