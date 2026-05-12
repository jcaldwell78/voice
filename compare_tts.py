"""
TTS Engine Comparison: Kokoro vs Piper vs Coqui

Setup:
    python -m venv .venv
    source .venv/bin/activate  # macOS/Linux
    pip install -r requirements.txt
    brew install espeak-ng  # macOS (required for Kokoro + Piper)

Piper model download (run once):
    python compare_tts.py --download-piper

Usage:
    python compare_tts.py "Your text here"
    python compare_tts.py --text-file input.txt
    python compare_tts.py  # uses built-in sample text
"""

import argparse
import time
import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

# ── Output directory ──────────────────────────────────────────────────────────

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLE_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Natural language processing has come a long way in recent years, "
    "and modern text-to-speech systems can sound remarkably human."
)

# ── Base class ────────────────────────────────────────────────────────────────

@dataclass
class SynthResult:
    engine: str
    output_path: Path
    duration_sec: float       # audio length
    elapsed_sec: float        # wall time to synthesize
    sample_rate: int
    success: bool
    error: Optional[str] = None

    @property
    def realtime_factor(self) -> Optional[float]:
        """< 1.0 means faster than real-time."""
        if self.duration_sec > 0:
            return self.elapsed_sec / self.duration_sec
        return None


class TTSEngine(ABC):
    name: str

    @abstractmethod
    def synthesize(self, text: str, output_path: Path) -> SynthResult:
        ...

    def _make_result(self, output_path: Path, elapsed: float, success: bool, error=None) -> SynthResult:
        duration = 0.0
        sample_rate = 0
        if success and output_path.exists():
            data, sample_rate = sf.read(str(output_path))
            duration = len(data) / sample_rate
        return SynthResult(
            engine=self.name,
            output_path=output_path,
            duration_sec=duration,
            elapsed_sec=elapsed,
            sample_rate=sample_rate,
            success=success,
            error=error,
        )


# ── Kokoro ────────────────────────────────────────────────────────────────────

class KokoroEngine(TTSEngine):
    name = "Kokoro"

    # Good English voices: af_heart, af_bella, am_adam, bf_emma
    VOICE = "af_heart"
    # VOICE = "af_bella"
    # VOICE = "am_adam"
    # VOICE = "bf_emma"
    # VOICE = "ef_dora" # Spanish

    def __init__(self):
        try:
            from kokoro import KPipeline
            self._pipeline = KPipeline(lang_code="a")  # 'a' = American English
            self._ready = True
        except ImportError as e:
            self._ready = False
            self._import_error = str(e)

    def synthesize(self, text: str, output_path: Path) -> SynthResult:
        if not self._ready:
            return self._make_result(output_path, 0, False, f"Import failed: {self._import_error}")

        try:
            start = time.perf_counter()
            chunks = []
            sample_rate = 24000  # Kokoro default

            for _, _, audio in self._pipeline(text, voice=self.VOICE):
                chunks.append(audio)

            audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
            elapsed = time.perf_counter() - start

            sf.write(str(output_path), audio, sample_rate)
            return self._make_result(output_path, elapsed, True)

        except Exception as e:
            return self._make_result(output_path, 0, False, str(e))


# ── Piper ─────────────────────────────────────────────────────────────────────
# Uses the piper binary via subprocess — avoids the piper-tts Python package,
# which doesn't support Python 3.10 (requires <3.10 or >=3.11).
#
# Apple Silicon note: Piper's macOS release is x86_64 only (the aarch64 archive
# is mislabeled). It runs via Rosetta 2, but needs x86_64 espeak-ng:
#   arch -x86_64 /usr/local/bin/brew install espeak-ng
# (requires x86_64 Homebrew at /usr/local — install once with:
#   arch -x86_64 /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)")

PIPER_MODEL_DIR = Path("models/piper")
PIPER_MODEL_NAME = "en_US-lessac-high"  # high-quality English voice
PIPER_BINARY = Path("piper/piper")      # extracted from the release archive

_IS_APPLE_SILICON = (
    __import__("platform").system() == "Darwin"
    and __import__("platform").machine() == "arm64"
)
_X86_ESPEAK = Path("/usr/local/lib/libespeak-ng.1.dylib")  # Rosetta Homebrew


class PiperEngine(TTSEngine):
    name = "Piper"

    def __init__(self):
        model_path = PIPER_MODEL_DIR / f"{PIPER_MODEL_NAME}.onnx"
        if not PIPER_BINARY.exists():
            self._ready = False
            self._import_error = "Piper binary not found. Run: python compare_tts.py --download-piper"
        elif not model_path.exists():
            self._ready = False
            self._import_error = "Model not found. Run: python compare_tts.py --download-piper"
        elif _IS_APPLE_SILICON and not _X86_ESPEAK.exists():
            self._ready = False
            self._import_error = (
                "Piper on Apple Silicon requires x86_64 espeak-ng via Rosetta. "
                "See instructions at the top of this file."
            )
        else:
            self._model_path = model_path
            self._ready = True

    def synthesize(self, text: str, output_path: Path) -> SynthResult:
        if not self._ready:
            return self._make_result(output_path, 0, False, self._import_error)

        import subprocess
        try:
            start = time.perf_counter()
            cmd = [str(PIPER_BINARY), "--model", str(self._model_path), "--output_file", str(output_path)]
            if _IS_APPLE_SILICON:
                # Run x86_64 binary under Rosetta 2; x86_64 dylibs live in /usr/local
                cmd = ["/usr/bin/arch", "-x86_64"] + cmd
            proc = subprocess.run(cmd, input=text.encode(), capture_output=True)
            elapsed = time.perf_counter() - start
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.decode().strip())
            return self._make_result(output_path, elapsed, True)

        except Exception as e:
            return self._make_result(output_path, 0, False, str(e))


def download_piper_model():
    """Download the Piper binary + voice model."""
    import urllib.request
    import tarfile
    import platform

    # ── Binary ──
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "darwin":
        archive_name = "piper_macos_x64.tar.gz" if "x86" in machine else "piper_macos_aarch64.tar.gz"
    elif system == "linux":
        archive_name = "piper_linux_x86_64.tar.gz" if "x86_64" in machine else "piper_linux_aarch64.tar.gz"
    else:
        print(f"Unsupported platform: {system}. Download piper manually from GitHub releases.")
        return

    if not PIPER_BINARY.exists():
        release_url = f"https://github.com/rhasspy/piper/releases/latest/download/{archive_name}"
        archive_path = Path(archive_name)
        print(f"  Downloading piper binary ({archive_name}) ...")
        urllib.request.urlretrieve(release_url, str(archive_path))
        print(f"  Extracting ...")
        with tarfile.open(archive_path) as tar:
            tar.extractall(".")
        archive_path.unlink()
        print(f"  Piper binary ready at {PIPER_BINARY}")
    else:
        print(f"  Already downloaded: piper binary")

    # ── Voice model ──
    PIPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    files = [f"{PIPER_MODEL_NAME}.onnx", f"{PIPER_MODEL_NAME}.onnx.json"]
    for filename in files:
        dest = PIPER_MODEL_DIR / filename
        if dest.exists():
            print(f"  Already downloaded: {filename}")
            continue
        url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/high/{filename}"
        print(f"  Downloading {filename} ...")
        urllib.request.urlretrieve(url, str(dest))
        print(f"  Saved to {dest}")

    print("Piper ready.")


# ── Coqui ─────────────────────────────────────────────────────────────────────

def _scarf_ssl_patch():
    """
    Context manager that disables SSL verification only for scarf.sh requests.
    scarf.sh (Coqui's download proxy) uses a self-signed cert not in any CA bundle.
    """
    import contextlib
    import requests

    @contextlib.contextmanager
    def _patch():
        original_send = requests.Session.send

        def patched_send(self, request, **kwargs):
            if request.url and "scarf.sh" in request.url:
                kwargs["verify"] = False
            return original_send(self, request, **kwargs)

        requests.Session.send = patched_send
        try:
            yield
        finally:
            requests.Session.send = original_send

    return _patch()


def download_coqui_model():
    """Pre-download the Coqui model so it's cached before the comparison run."""
    try:
        from TTS.api import TTS
        print("  Downloading Coqui model (this may take a minute) ...")
        with _scarf_ssl_patch():
            TTS(model_name=CoquiEngine.MODEL, progress_bar=True, gpu=False)
        print("  Coqui model ready.")
    except ImportError:
        print("  TTS package not installed. Run: pip install -r requirements.txt")


class CoquiEngine(TTSEngine):
    name = "Coqui"

    # Fast, reasonable-quality English model (~100MB, no GPU needed)
    MODEL = "tts_models/en/ljspeech/glow-tts"

    def __init__(self):
        try:
            from TTS.api import TTS
            with _scarf_ssl_patch():
                self._tts = TTS(model_name=self.MODEL, progress_bar=False, gpu=False)
            self._ready = True
        except ImportError as e:
            self._ready = False
            self._import_error = str(e)

    def synthesize(self, text: str, output_path: Path) -> SynthResult:
        if not self._ready:
            return self._make_result(output_path, 0, False, f"Import failed: {self._import_error}")

        try:
            start = time.perf_counter()
            self._tts.tts_to_file(text=text, file_path=str(output_path))
            elapsed = time.perf_counter() - start
            return self._make_result(output_path, elapsed, True)

        except Exception as e:
            return self._make_result(output_path, 0, False, str(e))


# ── Runner ────────────────────────────────────────────────────────────────────

def run_comparison(text: str) -> list[SynthResult]:
    engines: list[TTSEngine] = [
        KokoroEngine(),
        PiperEngine(),
        CoquiEngine(),
    ]

    print(f"\nText ({len(text)} chars):\n  \"{text[:80]}{'...' if len(text) > 80 else ''}\"\n")
    print("Synthesizing...\n")

    results = []
    for engine in engines:
        print(f"  [{engine.name}] ", end="", flush=True)
        output_path = OUTPUT_DIR / f"{engine.name.lower()}_output.wav"
        result = engine.synthesize(text, output_path)
        results.append(result)

        if result.success:
            print(
                f"done — {result.elapsed_sec:.2f}s synthesis, "
                f"{result.duration_sec:.2f}s audio, "
                f"RTF {result.realtime_factor:.2f}x"
            )
        else:
            print(f"FAILED — {result.error}")

    return results


def print_report(results: list[SynthResult]):
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    header = f"{'Engine':<10} {'Status':<8} {'Synth time':>12} {'Audio len':>10} {'RTF':>8} {'Output'}"
    print(header)
    print("-" * 60)

    for r in results:
        if r.success:
            status = "OK"
            synth = f"{r.elapsed_sec:.2f}s"
            audio = f"{r.duration_sec:.2f}s"
            rtf = f"{r.realtime_factor:.2f}x"
            out = str(r.output_path)
        else:
            status = "FAILED"
            synth = audio = rtf = "—"
            out = r.error[:40] if r.error else ""

        print(f"{r.engine:<10} {status:<8} {synth:>12} {audio:>10} {rtf:>8}  {out}")

    print("=" * 60)

    successful = [r for r in results if r.success]
    if successful:
        fastest = min(successful, key=lambda r: r.elapsed_sec)
        best_rtf = min(successful, key=lambda r: r.realtime_factor)
        print(f"\nFastest synthesis : {fastest.engine} ({fastest.elapsed_sec:.2f}s)")
        print(f"Best RTF          : {best_rtf.engine} ({best_rtf.realtime_factor:.2f}x)")
        print(f"\nAudio files saved in: {OUTPUT_DIR.resolve()}/")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compare Kokoro, Piper, and Coqui TTS engines")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("text", nargs="?", help="Text to synthesize")
    group.add_argument("--text-file", metavar="FILE", help="Read text from file")
    group.add_argument("--download-piper", action="store_true", help="Download Piper binary + voice model and exit")
    group.add_argument("--download-coqui", action="store_true", help="Pre-download Coqui model and exit")
    args = parser.parse_args()

    if args.download_piper:
        print("Downloading Piper...")
        download_piper_model()
        sys.exit(0)

    if args.download_coqui:
        print("Downloading Coqui model...")
        download_coqui_model()
        sys.exit(0)

    if args.text_file:
        text = Path(args.text_file).read_text().strip()
    elif args.text:
        text = args.text
    else:
        text = SAMPLE_TEXT

    results = run_comparison(text)
    print_report(results)


if __name__ == "__main__":
    main()
