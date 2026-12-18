#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "pyannote.audio>=3.3",
#     "numpy>=1.24",
# ]
# ///
"""Speaker diarization helper for listen.py: who spoke when.

Reads a 16 kHz mono 16-bit WAV, runs a pyannote pipeline and prints JSON:
{"turns": [{"start": s, "end": s, "speaker": "SPEAKER_00"}, ...]}

Needs a Hugging Face access token in HF_TOKEN, and the model's terms accepted
on its Hugging Face page. Kept in its own script so its large dependencies
(PyTorch) are only installed by people who use --speakers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
import wave

import numpy as np

DEFAULT_MODEL = "pyannote/speaker-diarization-community-1"


def find_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        return token
    if sys.platform == "win32":  # set with `setx` but the app was not restarted yet
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                return winreg.QueryValueEx(key, "HF_TOKEN")[0]
        except OSError:
            return None
    return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--num-speakers", type=int, default=None)
    args = p.parse_args()

    token = find_token()
    if not token:
        print("error: no Hugging Face token. Create a Read token at "
              "https://huggingface.co/settings/tokens and store it in the HF_TOKEN "
              "environment variable.", file=sys.stderr)
        return 3

    warnings.filterwarnings("ignore")
    import torch
    from pyannote.audio import Pipeline

    try:
        try:
            pipeline = Pipeline.from_pretrained(args.model, token=token)
        except TypeError:  # pyannote.audio 3.x
            pipeline = Pipeline.from_pretrained(args.model, use_auth_token=token)
    except Exception as exc:
        pipeline, err = None, exc
    else:
        err = None
    if pipeline is None:
        print(f"error: could not load {args.model}: {err}. Make sure you accepted the "
              f"model's terms at https://huggingface.co/{args.model} with the same "
              "account as the token.", file=sys.stderr)
        return 4

    with wave.open(args.wav) as w:
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    audio = torch.from_numpy(pcm.astype(np.float32) / 32768.0).unsqueeze(0)

    options = {"num_speakers": args.num_speakers} if args.num_speakers else {}
    out = pipeline({"waveform": audio, "sample_rate": sr}, **options)
    ann = (getattr(out, "exclusive_speaker_diarization", None)
           or getattr(out, "speaker_diarization", None) or out)
    turns = [{"start": round(seg.start, 2), "end": round(seg.end, 2), "speaker": str(label)}
             for seg, _, label in ann.itertracks(yield_label=True)]
    print(json.dumps({"model": args.model, "turns": turns}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
