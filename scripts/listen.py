#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "soundcard>=0.4.3",
#     "numpy>=1.24",
#     "faster-whisper>=1.1.0",
#     "pillow>=10.0",
# ]
# ///
"""Let an AI assistant hear what the computer is playing.

Captures the system audio output (speaker / headphone loopback) or a microphone,
then reports loudness and spectrum facts plus a local Whisper transcript in
whatever language is being spoken. Nothing leaves the machine.

Subcommands
  devices              list output devices (speakers) and microphones
  listen [options]     record, analyse and transcribe (the default)
  transcribe FILE      analyse and transcribe an existing audio/video file

Run `uv run listen.py <subcommand> --help` for the options.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import wave
import zlib
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

SILENCE_DB = -50.0          # frames quieter than this count as silent
SPARK = "▁▂▃▄▅▆▇█"
KEEP_CAPTURES = 20          # captures kept in the default temp folder
# A Traditional Chinese sentence ("The following sentences are in Traditional Chinese.")
# given to Whisper as its initial prompt; it makes Whisper write Mandarin in
# Traditional rather than Simplified characters.
TRADITIONAL_HINT = "以下是繁體中文的句子。"
DEFAULT_ROOT = Path(tempfile.gettempdir()) / "system-audio-listener"


# --------------------------------------------------------------------------- utils

def eprint(*args) -> None:
    print(*args, file=sys.stderr, flush=True)


def setup_stdio() -> None:
    # Never crash on characters the console code page cannot show; the UTF-8
    # report.md written next to the audio is the lossless copy.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


def to_db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), 1e-10))


def fmt_ts(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def text_repetition(text: str) -> float:
    """zlib compression ratio of a text; above ~2.4 means it repeats itself."""
    data = text.encode("utf-8")
    if len(data) < 40:
        return 1.0
    return len(data) / len(zlib.compress(data))


def die(msg: str, code: int = 2) -> None:
    eprint(f"error: {msg}")
    sys.exit(code)


# --------------------------------------------------------------------------- devices

def import_soundcard():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import soundcard as sc
    except Exception as exc:  # no audio backend, missing libpulse, ...
        die(f"could not load the 'soundcard' audio library: {exc}")
    return sc


def match_device(devices, query: str):
    q = query.lower()
    exact = [d for d in devices if d.name.lower() == q]
    if exact:
        return exact[0]
    part = [d for d in devices if q in d.name.lower()]
    if len(part) == 1:
        return part[0]
    if not part:
        die(f"no device matches '{query}'. Run the 'devices' subcommand to see the names.")
    die(f"'{query}' matches several devices: " + " | ".join(d.name for d in part)
        + ". Use a longer part of the name.")


def open_source(sc, source: str, device: str | None):
    """Return (recordable microphone object, human-readable label)."""
    if source == "mic":
        mics = sc.all_microphones(include_loopback=False)
        if not mics:
            die("no microphone found.")
        mic = match_device(mics, device) if device else sc.default_microphone()
        return mic, f"microphone: {mic.name}"

    speakers = sc.all_speakers()
    if not speakers:
        die("no audio output device found.")
    spk = match_device(speakers, device) if device else sc.default_speaker()
    loopbacks = [m for m in sc.all_microphones(include_loopback=True)
                 if getattr(m, "isloopback", False)]
    chosen = next((m for m in loopbacks if m.id == spk.id), None) \
        or next((m for m in loopbacks if spk.name in m.name), None)
    if chosen is None:
        hint = ""
        if sys.platform == "darwin":
            hint = (" macOS has no built-in way to record what the speakers play. Install a virtual"
                    " device such as BlackHole, send the output to it (for example through a"
                    " Multi-Output Device in Audio MIDI Setup), then run with"
                    " --source mic --device BlackHole.")
        die(f"cannot capture what '{spk.name}' is playing on this system.{hint}")
    return chosen, f"speaker loopback: {spk.name}"


def cmd_devices(args) -> int:
    sc = import_soundcard()
    try:
        default_spk = sc.default_speaker().name
    except Exception:
        default_spk = None
    try:
        default_mic = sc.default_microphone().name
    except Exception:
        default_mic = None
    speakers = [{"name": s.name, "default": s.name == default_spk} for s in sc.all_speakers()]
    mics = [{"name": m.name, "default": m.name == default_mic}
            for m in sc.all_microphones(include_loopback=False)]
    if args.json:
        print(json.dumps({"outputs": speakers, "microphones": mics}, ensure_ascii=False, indent=2))
        return 0
    print("Output devices (what `listen` can capture; pass part of a name to --device):")
    for s in speakers:
        print(f"  {'*' if s['default'] else ' '} {s['name']}")
    print("Microphones (use with --source mic):")
    for m in mics:
        print(f"  {'*' if m['default'] else ' '} {m['name']}")
    print("* = system default")
    return 0


# --------------------------------------------------------------------------- capture

def capture(mic, seconds: float, samplerate: int, stop_on_silence: float | None,
            silence_db: float):
    block = max(1, int(samplerate * 0.2))
    max_frames = int(seconds * samplerate)
    chunks: list[np.ndarray] = []
    total, heard, quiet, stopped_early = 0, False, 0.0, False
    deadline = time.monotonic() + seconds + 15  # guard against a stalled device
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "data discontinuity" warnings are harmless
        with mic.recorder(samplerate=samplerate) as rec:
            try:
                while total < max_frames:
                    data = rec.record(numframes=min(block, max_frames - total))
                    if data.size == 0:
                        if time.monotonic() > deadline:
                            break
                        continue
                    if data.ndim == 1:
                        data = data[:, None]
                    chunks.append(np.asarray(data, dtype=np.float32))
                    total += len(data)
                    if stop_on_silence:
                        level = to_db(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
                        if level > silence_db:
                            heard, quiet = True, 0.0
                        else:
                            quiet += len(data) / samplerate
                        if heard and quiet >= stop_on_silence:
                            stopped_early = True
                            break
                    if time.monotonic() > deadline:
                        break
            except KeyboardInterrupt:
                stopped_early = True
    audio = np.concatenate(chunks) if chunks else np.zeros((0, 1), np.float32)
    return audio, stopped_early


def write_wav(path: Path, audio: np.ndarray, samplerate: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(audio.shape[1])
        w.setsampwidth(2)
        w.setframerate(samplerate)
        w.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------- analysis

def analyze(mono: np.ndarray, sr: int, silence_db: float = SILENCE_DB) -> dict:
    n = len(mono)
    duration = n / sr if sr else 0.0
    if n == 0:
        return {"duration_s": 0.0, "verdict": "empty", "verdict_text": "nothing was captured"}
    mono64 = mono.astype(np.float64)
    peak = float(np.max(np.abs(mono64)))
    rms = float(np.sqrt(np.mean(mono64 ** 2)))

    hop = max(1, int(sr * 0.1))
    m = n // hop
    frames = (np.sqrt(np.mean(mono64[: m * hop].reshape(m, hop) ** 2, axis=1))
              if m else np.array([rms]))
    frames_db = 20 * np.log10(np.maximum(frames, 1e-10))
    silent_fraction = float(np.mean(frames_db < silence_db))

    cols = int(min(60, max(1, math.ceil(duration))))
    edges = np.linspace(0, len(frames), cols + 1).astype(int)
    timeline = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = frames[a:max(b, a + 1)]
        level = to_db(np.sqrt(np.mean(seg ** 2)))
        timeline.append("." if level < silence_db else
                        SPARK[int(np.clip((level + 60) / 60 * 8, 0, 7))])

    result = {
        "duration_s": round(duration, 2),
        "peak_dbfs": round(to_db(peak), 1),
        "rms_dbfs": round(to_db(rms), 1),
        "silent_fraction": round(silent_fraction, 3),
        "loudness_timeline": "".join(timeline),
        "timeline_seconds_per_char": round(duration / cols, 2),
    }

    if peak == 0.0:
        result["verdict"] = "digital_silence"
        result["verdict_text"] = ("digital silence: no sound reached this device (playback paused or "
                                  "muted, or the sound is going to a different output device)")
        return result
    if result["rms_dbfs"] < -60 or silent_fraction > 0.97:
        result["verdict"] = "near_silence"
        result["verdict_text"] = "essentially silent (only very faint sound)"
        return result
    result["verdict"] = "sound"
    result["verdict_text"] = "sound present"

    nfft = 4096 if sr >= 32000 else 2048
    if n >= nfft:
        starts = np.linspace(0, n - nfft, num=int(min(400, (n - nfft) // nfft + 1))).astype(int)
        win = np.hanning(nfft)
        power = np.zeros(nfft // 2 + 1)
        for i in range(0, len(starts), 64):
            block = np.stack([mono64[s:s + nfft] for s in starts[i:i + 64]]) * win
            power += np.sum(np.abs(np.fft.rfft(block, axis=1)) ** 2, axis=0)
        freqs = np.fft.rfftfreq(nfft, 1 / sr)
        valid = freqs >= 20
        total = power[valid].sum()
        if total > 0:
            def share(lo, hi):
                sel = (freqs >= lo) & (freqs < hi)
                return round(float(power[sel].sum() / total), 3)
            result["spectrum"] = {
                "low_20_250hz": share(20, 250),
                "mid_250_4khz": share(250, 4000),
                "high_4khz_up": share(4000, sr),
                "centroid_hz": int((freqs[valid] * power[valid]).sum() / total),
                "strongest_hz": int(freqs[valid][np.argmax(power[valid])]),
            }
    return result


# --------------------------------------------------------------------------- spectrogram

_INFERNO = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
                     [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]], float)


def _colormap(v: np.ndarray) -> np.ndarray:
    x = np.clip(v, 0, 1) * (len(_INFERNO) - 1)
    i = np.clip(x.astype(int), 0, len(_INFERNO) - 2)
    t = (x - i)[..., None]
    return (_INFERNO[i] * (1 - t) + _INFERNO[i + 1] * t).astype(np.uint8)


def save_spectrogram(mono: np.ndarray, sr: int, path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    mono = mono.astype(np.float32)
    nfft = 2048 if sr >= 32000 else 1024
    if len(mono) < nfft:
        mono = np.pad(mono, (0, nfft - len(mono)))
    n = len(mono)
    duration = n / sr
    width = int(min(1200, max(300, n // 512)))
    starts = np.linspace(0, n - nfft, width).astype(int)
    win = np.hanning(nfft).astype(np.float32)
    spec = np.empty((nfft // 2 + 1, width), np.float32)
    col_db = np.empty(width, np.float32)
    for i in range(0, width, 128):
        idx = starts[i:i + 128]
        fr = np.stack([mono[s:s + nfft] for s in idx])
        col_db[i:i + len(idx)] = 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-10)
        spec[:, i:i + len(idx)] = (np.abs(np.fft.rfft(fr * win, axis=1)) ** 2).T
    db = 10 * np.log10(spec + 1e-12)
    db = np.clip((db - (db.max() - 80)) / 80, 0, 1)

    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    fmin, fmax = 40.0, min(sr / 2, 16000.0)
    H = 320
    row_f = fmax * (fmin / fmax) ** (np.arange(H) / (H - 1))      # top row = fmax
    rows = np.clip(np.searchsorted(freqs, row_f), 0, len(freqs) - 1)
    spec_img = Image.fromarray(_colormap(db[rows]), "RGB")

    L, R, T, STRIP, GAP, B = 64, 12, 26, 56, 8, 30
    W = L + width + R
    canvas = Image.new("RGB", (W, T + STRIP + GAP + H + B), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    canvas.paste(spec_img, (L, T + STRIP + GAP))

    # loudness strip (-60..0 dBFS)
    y0 = T
    draw.rectangle([L, y0, L + width - 1, y0 + STRIP - 1], fill=(36, 36, 44))
    for x, v in enumerate(col_db):
        h = int(np.clip((v + 60) / 60, 0, 1) * (STRIP - 2))
        if h > 0:
            draw.line([L + x, y0 + STRIP - 1, L + x, y0 + STRIP - 1 - h], fill=(120, 200, 255))
    draw.text((4, y0), "0 dBFS", fill=(200, 200, 200), font=font)
    draw.text((4, y0 + STRIP - 12), "-60", fill=(200, 200, 200), font=font)

    # frequency labels
    ys = T + STRIP + GAP
    for f, label in [(100, "100 Hz"), (300, "300"), (1000, "1 kHz"), (3000, "3k"),
                     (10000, "10 kHz")]:
        if fmin < f < fmax:
            y = ys + int(math.log(fmax / f) / math.log(fmax / fmin) * (H - 1))
            draw.line([L - 4, y, L - 1, y], fill=(200, 200, 200))
            draw.text((4, y - 6), label, fill=(200, 200, 200), font=font)

    # time labels
    step = next((s for s in [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200]
                 if duration / s <= 12), 1800)
    t = 0.0
    while t <= duration + 1e-6:
        x = L + int(t / duration * (width - 1))
        draw.line([x, ys + H, x, ys + H + 4], fill=(200, 200, 200))
        draw.text((x - 8, ys + H + 8), f"{t:g}s", fill=(200, 200, 200), font=font)
        t += step
    draw.text((L, 6), f"loudness (top) and spectrogram (log frequency)  |  {duration:.1f} s, {sr} Hz",
              fill=(230, 230, 230), font=font)
    canvas.save(path)


# --------------------------------------------------------------------------- whisper

def load_audio_16k(path: Path) -> np.ndarray:
    """Decode any audio/video file to 16 kHz mono float32 with PyAV.

    Done here rather than through faster_whisper.decode_audio, which breaks
    whenever PyAV changes its open() signature.
    """
    try:
        import av
    except Exception as exc:
        die(f"could not load PyAV to decode {path.name}: {exc}")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    parts: list[np.ndarray] = []
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                die(f"{path.name} has no audio track.")
            for frame in container.decode(audio=0):
                frame.pts = None
                for out in resampler.resample(frame):
                    parts.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):
                parts.append(out.to_ndarray().reshape(-1))
    except Exception as exc:  # corrupt or unsupported file
        die(f"could not decode {path.name}: {exc}")
    if not parts:
        return np.zeros(0, np.float32)
    return np.concatenate(parts).astype(np.float32) / 32768.0


def run_whisper(audio_16k: np.ndarray, args) -> dict:
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        die(f"could not load faster-whisper: {exc}. Install it with: pip install faster-whisper")

    compute_type = args.compute_type or ("float16" if args.whisper_device == "cuda" else "int8")
    kwargs = dict(device=args.whisper_device, compute_type=compute_type,
                  cpu_threads=max(1, min(8, os.cpu_count() or 4)))
    started = time.time()
    try:
        model = WhisperModel(args.model, local_files_only=True, **kwargs)
    except Exception:
        eprint(f"Downloading the Whisper '{args.model}' model (first use only; "
               "small is about 0.5 GB, large-v3-turbo about 1.6 GB)...")
        model = WhisperModel(args.model, **kwargs)

    options = dict(language=args.language, beam_size=5, vad_filter=not args.no_vad,
                   condition_on_previous_text=False)
    if args.multilingual:
        options["multilingual"] = True
    prompt = " ".join(p for p in (TRADITIONAL_HINT if args.traditional_chinese else None,
                                  args.prompt) if p)
    if prompt:
        options["initial_prompt"] = prompt
    eprint(f"Transcribing with Whisper '{args.model}' on {args.whisper_device}...")
    segments, info = model.transcribe(audio_16k, **options)

    segs = []
    for s in segments:
        text = s.text.strip()
        if not text:
            continue
        # Whisper's own compression_ratio covers the whole 30 s window, so audio that
        # legitimately repeats (a looping announcement) would be flagged; measure
        # repetition inside this segment's text instead (catches "thank you thank you..." loops).
        low_conf = (s.avg_logprob < -1.0
                    or (s.no_speech_prob > 0.6 and s.avg_logprob < -0.6)
                    or text_repetition(text) > 2.4)
        seg = {"start": round(s.start, 2), "end": round(s.end, 2), "text": text,
               "low_confidence": bool(low_conf),
               "avg_logprob": round(s.avg_logprob, 3),
               "no_speech_prob": round(s.no_speech_prob, 3)}
        lang = getattr(s, "language", None)
        if lang:
            seg["language"] = lang
        segs.append(seg)

    speech = getattr(info, "duration_after_vad", None)
    return {
        "model": args.model,
        "language": info.language if segs else None,
        "language_probability": round(info.language_probability, 3) if segs else None,
        "speech_seconds": round(speech, 2) if speech is not None else None,
        "segments": segs,
        "text": " ".join(s["text"] for s in segs),
        "seconds_taken": round(time.time() - started, 1),
    }



# --------------------------------------------------------------------------- speakers

def add_speakers(transcript: dict, audio_16k: np.ndarray, args) -> None:
    """Label each transcript segment with a speaker letter using scripts/diarize.py."""
    if not transcript["segments"]:
        return
    script = Path(__file__).with_name("diarize.py")
    eprint("Finding who speaks when (first use installs PyTorch and downloads the model)...")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "mono16k.wav"
        write_wav(wav, audio_16k.reshape(-1, 1), 16000)
        cmd = [str(script), str(wav)]
        if args.num_speakers:
            cmd += ["--num-speakers", str(args.num_speakers)]
        uv = shutil.which("uv")
        cmd = [uv, "run", "--quiet"] + cmd if uv else [sys.executable] + cmd
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
    if proc.returncode != 0:
        msg = (proc.stderr.strip().splitlines() or ["unknown error"])[-1]
        eprint(f"Speaker labels skipped: {msg}")
        transcript["speaker_error"] = msg
        return
    turns = json.loads(proc.stdout.strip().splitlines()[-1])["turns"]
    letters: dict[str, str] = {}
    for seg in transcript["segments"]:
        best, best_overlap = None, 0.0
        for t in turns:
            overlap = min(seg["end"], t["end"]) - max(seg["start"], t["start"])
            if overlap > best_overlap:
                best, best_overlap = t["speaker"], overlap
        if best is not None:
            if best not in letters:
                letters[best] = chr(ord("A") + len(letters)) if len(letters) < 26 else best
            seg["speaker"] = letters[best]
    transcript["speakers"] = len(letters)

# --------------------------------------------------------------------------- report

def render_report(res: dict) -> str:
    a = res["analysis"]
    lines = ["# Audio report", ""]
    lines.append(f"- Source: {res['source']}")
    if "captured_at" in res:
        lines.append(f"- Captured: {res['captured_at']}, {a['duration_s']} s"
                     f" ({res['samplerate']} Hz, {res['channels']} ch)"
                     + (" — stopped after the sound ended" if res.get("stopped_early") else ""))
    else:
        lines.append(f"- Duration: {a['duration_s']} s")
    lines.append(f"- Verdict: {a['verdict_text']}")
    if "rms_dbfs" in a and a["verdict"] != "digital_silence":
        lines.append(f"- Level: RMS {a['rms_dbfs']} dBFS, peak {a['peak_dbfs']} dBFS, "
                     f"{round(a['silent_fraction'] * 100)}% of the time silent")
        lines.append(f"- Loudness over time (1 char = {a['timeline_seconds_per_char']} s, "
                     f"'.' = silent): {a['loudness_timeline']}")
    sp = a.get("spectrum")
    if sp:
        lines.append(f"- Spectrum: low {round(sp['low_20_250hz'] * 100)}% / "
                     f"mid {round(sp['mid_250_4khz'] * 100)}% / "
                     f"high {round(sp['high_4khz_up'] * 100)}% of energy; "
                     f"centroid {sp['centroid_hz']} Hz; strongest {sp['strongest_hz']} Hz")

    tr = res.get("transcript")
    if tr is not None:
        lines.append("")
        if tr["segments"]:
            lang = tr["language"]
            prob = tr["language_probability"]
            speech = tr["speech_seconds"]
            lines.append(f"## Transcript (detected language: {lang}, {round(prob * 100)}% sure; "
                         f"model {tr['model']}"
                         + (f"; about {speech} s of speech" if speech is not None else "") + ")")
            lines.append("")
            for s in tr["segments"]:
                flag = "  [low confidence]" if s["low_confidence"] else ""
                lng = f" ({s['language']})" if s.get("language") and s["language"] != lang else ""
                who = f" Speaker {s['speaker']}:" if s.get("speaker") else ""
                lines.append(f"[{fmt_ts(s['start'])} - {fmt_ts(s['end'])}]{lng}{who} {s['text']}{flag}")
        elif a.get("verdict") in ("digital_silence", "empty"):
            lines.append("## Transcript")
            lines.append("")
            lines.append("Skipped: no sound was captured.")
        else:
            lines.append("## Transcript")
            lines.append("")
            lines.append("No speech detected (the voice detector found no talking: "
                         "music, sound effects, noise or silence only).")

    files = res.get("files", {})
    if files:
        lines.append("")
        lines.append("Files: " + ", ".join(f"{k}: {v}" for k, v in files.items()))
    return "\n".join(lines) + "\n"


def make_out_dir(out_dir: str | None) -> Path:
    if out_dir:
        path = Path(out_dir)
    else:
        DEFAULT_ROOT.mkdir(parents=True, exist_ok=True)
        old = sorted(p for p in DEFAULT_ROOT.iterdir() if p.is_dir())
        for p in old[: max(0, len(old) - (KEEP_CAPTURES - 1))]:
            shutil.rmtree(p, ignore_errors=True)
        path = DEFAULT_ROOT / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path.mkdir(parents=True, exist_ok=True)
    return path


def finish(res: dict, out: Path, as_json: bool) -> None:
    res["files"]["report"] = str(out / "report.md")
    res["files"]["json"] = str(out / "result.json")
    report = render_report(res)
    (out / "report.md").write_text(report, encoding="utf-8")
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2) if as_json else report, flush=True)


# --------------------------------------------------------------------------- commands

def cmd_listen(args) -> int:
    sc = import_soundcard()
    mic, label = open_source(sc, args.source, args.device)
    out = make_out_dir(args.out_dir)
    extra = (f", stopping {args.stop_on_silence:g} s after the sound ends"
             if args.stop_on_silence else "")
    eprint(f"Listening to {label} for up to {args.seconds:g} s{extra}...")
    captured_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    audio, stopped_early = capture(mic, args.seconds, args.samplerate,
                                   args.stop_on_silence, SILENCE_DB)
    wav = out / "audio.wav"
    write_wav(wav, audio, args.samplerate)
    mono = audio.mean(axis=1) if audio.size else np.zeros(0, np.float32)

    res = {"source": label, "captured_at": captured_at, "samplerate": args.samplerate,
           "channels": int(audio.shape[1]), "stopped_early": stopped_early,
           "analysis": analyze(mono, args.samplerate), "files": {"audio": str(wav)}}
    if args.spectrogram and mono.size:
        png = out / "spectrogram.png"
        save_spectrogram(mono, args.samplerate, png)
        res["files"]["spectrogram"] = str(png)
    if not args.no_transcribe:
        if res["analysis"]["verdict"] in ("digital_silence", "empty"):
            res["transcript"] = {"model": args.model, "language": None,
                                 "language_probability": None, "speech_seconds": 0.0,
                                 "segments": [], "text": "", "seconds_taken": 0.0}
        else:
            audio_16k = load_audio_16k(wav)
            res["transcript"] = run_whisper(audio_16k, args)
            if args.speakers:
                add_speakers(res["transcript"], audio_16k, args)
    if args.discard_audio:
        wav.unlink(missing_ok=True)
        res["files"].pop("audio")
    finish(res, out, args.json)
    return 0


def cmd_transcribe(args) -> int:
    src = Path(args.file)
    if not src.is_file():
        die(f"file not found: {src}")
    sr = 16000
    mono = load_audio_16k(src)
    out = make_out_dir(args.out_dir)
    res = {"source": f"file: {src.name}", "analysis": analyze(mono, sr), "files": {}}
    if args.spectrogram and mono.size:
        png = out / "spectrogram.png"
        save_spectrogram(mono, sr, png)
        res["files"]["spectrogram"] = str(png)
    if not args.no_transcribe:
        res["transcript"] = run_whisper(mono, args)
        if args.speakers:
            add_speakers(res["transcript"], mono, args)
    finish(res, out, args.json)
    return 0


def add_whisper_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("transcription")
    g.add_argument("--no-transcribe", action="store_true",
                   help="only measure the sound, do not run speech recognition")
    g.add_argument("--model", default="small",
                   help="Whisper model: tiny, base, small (default), medium, large-v3-turbo, large-v3")
    g.add_argument("--language", default=None,
                   help="force a language code such as zh, en, ja (default: auto-detect)")
    g.add_argument("--multilingual", action="store_true",
                   help="re-detect the language for every 30 s chunk (mixed-language audio)")
    g.add_argument("--traditional-chinese", action="store_true",
                   help="write Mandarin in Traditional characters (Whisper defaults to Simplified)")
    g.add_argument("--speakers", action="store_true",
                   help="label who is speaking (Speaker A, B, ...); needs HF_TOKEN, see README")
    g.add_argument("--num-speakers", type=int, default=None,
                   help="with --speakers: the number of speakers, if known")
    g.add_argument("--prompt", default=None,
                   help="hint text for Whisper, such as names or jargon")
    g.add_argument("--no-vad", action="store_true",
                   help="do not skip non-speech parts before transcribing")
    g.add_argument("--whisper-device", default="cpu", choices=["cpu", "cuda"],
                   help="cuda needs an NVIDIA GPU with CUDA 12 and cuDNN 9 installed")
    g.add_argument("--compute-type", default=None,
                   help="CTranslate2 compute type (default int8 on cpu, float16 on cuda)")
    p.add_argument("--spectrogram", action="store_true",
                   help="also save spectrogram.png (loudness + frequencies over time)")
    p.add_argument("--out-dir", default=None,
                   help=f"where to save the files (default: a new folder in {DEFAULT_ROOT})")
    p.add_argument("--json", action="store_true", help="print JSON instead of the text report")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="listen.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd")

    d = sub.add_parser("devices", help="list output devices and microphones")
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_devices)

    li = sub.add_parser("listen", help="record what is playing, analyse and transcribe it")
    li.add_argument("--seconds", type=float, default=15.0,
                    help="how long to record, or the maximum with --stop-on-silence (default 15)")
    li.add_argument("--stop-on-silence", type=float, default=None, metavar="S",
                    help="once sound has been heard, stop after S seconds of silence")
    li.add_argument("--source", choices=["speaker", "mic"], default="speaker",
                    help="speaker = what the computer plays (default); mic = a microphone")
    li.add_argument("--device", default=None,
                    help="part of the device name (see `devices`); default: the system default")
    li.add_argument("--samplerate", type=int, default=48000)
    li.add_argument("--discard-audio", action="store_true",
                    help="delete the recorded WAV after analysis")
    add_whisper_args(li)
    li.set_defaults(func=cmd_listen)

    tr = sub.add_parser("transcribe", help="analyse and transcribe an existing audio/video file")
    tr.add_argument("file")
    add_whisper_args(tr)
    tr.set_defaults(func=cmd_transcribe)
    return parser


def main() -> int:
    setup_stdio()
    argv = sys.argv[1:]
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["listen"] + argv
    args = build_parser().parse_args(argv)
    if getattr(args, "language", None) in ("auto", ""):
        args.language = None
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
