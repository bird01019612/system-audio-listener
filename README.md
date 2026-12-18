# system-audio-listener

Let an AI hear what your computer is playing. This is a [Claude](https://claude.ai) skill, and it also works as a plain command-line tool.

It records whatever an output device is playing (speaker or headphone loopback: videos, online meetings, livestreams, music, games, any app), then:

- transcribes speech with a local Whisper model ([faster-whisper](https://github.com/SYSTRAN/faster-whisper)) into a **timestamped transcript**, auto-detecting the language and keeping the words in the language that was spoken
- measures loudness, how much of the time was silent and how the energy splits across frequency bands, so it can tell whether anything is playing at all
- optionally saves a spectrogram image, so the AI can also "look at" music or noise

Recording and speech recognition both run on your own computer. Nothing is uploaded.

## Installation

Requires [uv](https://docs.astral.sh/uv/), which sets up Python 3.12 and the packages automatically.

**Claude Code** (personal skill):

```bash
git clone https://github.com/bird01019612/system-audio-listener.git ~/.claude/skills/system-audio-listener
```

Windows PowerShell:

```powershell
git clone https://github.com/bird01019612/system-audio-listener.git "$HOME\.claude\skills\system-audio-listener"
```

Then just ask Claude things like "what is this video saying?" or "write down the key points of this meeting". To update, run `git pull` in that folder.

**Claude apps**: zip this folder (or package it as a `.skill` file) and upload it on Claude's Skills settings page. Recording has to run on your own computer; a cloud environment has no access to your sound card.

## Using it from the command line

```bash
uv run scripts/listen.py devices                          # list output devices and microphones
uv run scripts/listen.py listen --seconds 20              # record 20 s from the default output and transcribe it
uv run scripts/listen.py listen --device HDMI --seconds 30 --spectrogram
uv run scripts/listen.py listen --seconds 60 --stop-on-silence 2   # stop 2 s after the sound ends
uv run scripts/listen.py transcribe meeting.mp4           # transcribe an existing audio or video file
```

The first run downloads the packages (about 200 MB) and the Whisper `small` model (about 0.5 GB). After that it starts in a few seconds.

Common options:

| Option | Description |
|---|---|
| `--seconds N` | Recording length, or the maximum when used with `--stop-on-silence` (default 15) |
| `--stop-on-silence S` | Once sound has been heard, stop after S seconds of silence |
| `--device NAME` | Part of an output device name (see `devices`); default is the system default |
| `--source mic` | Record a microphone instead |
| `--language zh` | Force a language (default: auto-detect) |
| `--multilingual` | Re-detect the language every 30 s, for mixed-language audio |
| `--traditional-chinese` | Write Mandarin in Traditional characters (Whisper defaults to Simplified) |
| `--speakers` | Label who is speaking (`Speaker A`, `B`, ...); see "Speaker labels" below |
| `--num-speakers N` | With `--speakers`, the number of speakers if you know it |
| `--prompt TEXT` | Hint for Whisper, such as names or jargon |
| `--model base` / `large-v3-turbo` | Faster / more accurate (default `small`) |
| `--whisper-device cuda` | Use an NVIDIA GPU (needs CUDA 12 and cuDNN 9) |
| `--spectrogram` | Also save `spectrogram.png` |
| `--no-transcribe` | Only measure the sound, no speech recognition |
| `--json` | Print JSON instead of the text report |
| `--discard-audio` | Delete the recorded WAV after analysis |

The report is printed to the screen and also saved as `report.md` and `result.json` (UTF-8) in a temp folder. The 20 most recent captures are kept.

## Speaker labels (optional)

`--speakers` uses [pyannote](https://huggingface.co/pyannote/speaker-diarization-community-1) to tell voices apart. One-time setup:

1. Create a free [Hugging Face](https://huggingface.co) account.
2. Open the [model page](https://huggingface.co/pyannote/speaker-diarization-community-1), fill in the short form and accept the conditions.
3. Create a **Read** token at <https://huggingface.co/settings/tokens> and store it in the `HF_TOKEN` environment variable (Windows: `setx HF_TOKEN "hf_..."`, then restart your terminal or app). Never commit the token.

The first run installs PyTorch (about 1 GB). Labels are letters, not names, and quick hand-overs between speakers can be mislabelled.

## Platforms

- **Windows**: works out of the box (WASAPI loopback).
- **Linux**: PulseAudio or PipeWire (pipewire-pulse).
- **macOS**: there is no built-in loopback. Install a virtual audio device such as [BlackHole](https://github.com/ExistentialAudio/BlackHole), route the output to it, then use `listen --source mic --device BlackHole`.

## Privacy

- Recordings are written only to a local temp folder, and speech recognition runs locally.
- The microphone is recorded only when you ask for it.
- Only record content you have the right to record (for example, get the participants' consent before recording a meeting).

## License

MIT
