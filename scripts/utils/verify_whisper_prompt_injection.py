"""Verify that faster-whisper's `initial_prompt` actually conditions the decoder.

Runs whisper on a short downloaded audio sample with three prompt variants
(none / relevant / irrelevant) and prints hyps + char-level diff. Also smoke-tests
our `WhisperBackend` wrapper to confirm `prompt` is forwarded.

Usage:
    python scripts/utils/verify_whisper_prompt_injection.py [--model tiny|base|small|...]
"""

from __future__ import annotations

import argparse
import difflib
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


SAMPLE_URLS = [
    # OpenAI Whisper repo sample (Jackson speech, ~30s) - public, small.
    "https://github.com/openai/whisper/raw/main/tests/jfk.flac",
    # Mirror via githubusercontent
    "https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac",
]


def download_sample(dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in SAMPLE_URLS:
        try:
            print(f"[download] fetching {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            dest.write_bytes(data)
            print(f"[download] saved {dest} ({len(data)} bytes)")
            return dest
        except Exception as e:  # noqa: BLE001
            print(f"[download] failed: {e}")
            last_err = e
    raise RuntimeError(f"Could not download audio sample: {last_err}")


def load_audio(path: Path):
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        # crude resample via numpy interp; fine for sanity check
        n = int(round(len(audio) * 16000 / sr))
        idx_src = np.linspace(0, len(audio) - 1, n)
        audio = np.interp(idx_src, np.arange(len(audio)), audio).astype(np.float32)
        sr = 16000
    return audio, sr


def char_diff(a: str, b: str) -> str:
    sm = difflib.SequenceMatcher(a=a, b=b)
    ratio = sm.ratio()
    diff_lines = list(
        difflib.unified_diff(
            [a],
            [b],
            fromfile="hyp_a (no_prompt)",
            tofile="hyp_b (relevant_prompt)",
            lineterm="",
            n=0,
        )
    )
    return f"similarity_ratio={ratio:.4f}\n" + "\n".join(diff_lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", default="tiny", help="faster-whisper model size (tiny|base|small|medium|large-v3)"
    )
    ap.add_argument(
        "--compute-type",
        default="int8",
        help="compute_type for faster-whisper (int8|float16|float32)",
    )
    ap.add_argument("--device", default="cpu", help="cpu|cuda")
    args = ap.parse_args()

    import faster_whisper
    from faster_whisper import WhisperModel

    print("=" * 80)
    print("SECTION A: SETUP")
    print("=" * 80)
    print(f"faster_whisper version : {faster_whisper.__version__}")
    print(f"model                  : {args.model}")
    print(f"device / compute_type  : {args.device} / {args.compute_type}")

    audio_dir = REPO_ROOT / "scripts" / "utils" / "_test_audio"
    audio_path = download_sample(audio_dir / "jfk.flac")
    audio, sr = load_audio(audio_path)
    duration_s = len(audio) / sr
    print(f"audio                  : {audio_path}")
    print(f"duration_s             : {duration_s:.2f}s, sr={sr}")

    print("\n[load] loading WhisperModel ...")
    t0 = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    print(f"[load] done in {time.perf_counter() - t0:.1f}s")

    def run(prompt):
        segs, _info = model.transcribe(
            audio,
            language="en",
            beam_size=5,
            temperature=0.0,
            initial_prompt=prompt,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segs).strip()

    prompt_b = "africa neurons genome alzheimer"
    prompt_c = "random irrelevant keywords zyx qwerty fnord"

    print("\n[transcribe] hyp_a: no prompt ...")
    hyp_a = run(None)
    print("[transcribe] hyp_b: relevant prompt ...")
    hyp_b = run(prompt_b)
    print("[transcribe] hyp_c: irrelevant prompt ...")
    hyp_c = run(prompt_c)

    print("\n" + "=" * 80)
    print("SECTION B: HYPS")
    print("=" * 80)
    print(f"hyp_a (no prompt)     : {hyp_a!r}")
    print(f"hyp_b (relevant)      : {hyp_b!r}")
    print(f"hyp_c (irrelevant)    : {hyp_c!r}")

    print("\n" + "=" * 80)
    print("SECTION C: DIFFERENCES")
    print("=" * 80)
    print("\n[diff a -> b]")
    print(char_diff(hyp_a, hyp_b))
    print("\n[diff a -> c]")
    print(char_diff(hyp_a, hyp_c))
    print("\n[diff b -> c]")
    print(char_diff(hyp_b, hyp_c))

    differ_ab = hyp_a != hyp_b
    differ_ac = hyp_a != hyp_c
    differ_bc = hyp_b != hyp_c

    print("\n" + "=" * 80)
    print("SECTION D: OUR WhisperBackend wrapper")
    print("=" * 80)
    try:
        from src.keyword_biasing.inference.asr_backends.whisper_backend import WhisperBackend

        backend = WhisperBackend.__new__(WhisperBackend)
        backend._model = model
        backend._beam_size = 5
        backend._language = "en"
        backend._temperature = 0.0
        backend._no_speech_threshold = 0.6
        backend._condition_on_previous_text = False
        backend.model_id = args.model

        out_none = backend.transcribe(audio, prompt=None)
        out_list = backend.transcribe(audio, prompt=["africa", "neurons", "genome", "alzheimer"])
        out_str = backend.transcribe(audio, prompt="africa neurons genome alzheimer")
        print(f"backend(no prompt)      : {out_none['hyp']!r}")
        print(f"backend(list prompt)    : {out_list['hyp']!r}")
        print(f"backend(str prompt)     : {out_str['hyp']!r}")
        wrapper_matches_raw_b = out_str["hyp"] == hyp_b
        wrapper_matches_raw_a = out_none["hyp"] == hyp_a
        wrapper_list_eq_str = out_list["hyp"] == out_str["hyp"]
        print(
            f"\nwrapper(no prompt)  == raw hyp_a : {wrapper_matches_raw_a}\n"
            f"wrapper(str prompt) == raw hyp_b : {wrapper_matches_raw_b}\n"
            f"wrapper(list)       == wrapper(str): {wrapper_list_eq_str}"
        )
        wrapper_ok = wrapper_matches_raw_a and wrapper_matches_raw_b and wrapper_list_eq_str
    except Exception as e:  # noqa: BLE001
        print(f"[backend] FAILED to import or run: {e}")
        wrapper_ok = False

    print("\n" + "=" * 80)
    print("SECTION E: VERDICT")
    print("=" * 80)
    if differ_ab or differ_ac or differ_bc:
        verdict = "PROMPT WORKS"
    else:
        verdict = "PROMPT IGNORED (or audio is not prompt-sensitive)"

    print(f"hyp_a != hyp_b : {differ_ab}")
    print(f"hyp_a != hyp_c : {differ_ac}")
    print(f"hyp_b != hyp_c : {differ_bc}")
    print(f"wrapper OK     : {wrapper_ok}")
    print(f"\n>>> VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    sys.exit(main())
