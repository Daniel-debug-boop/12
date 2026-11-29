"""AIVoice: real-time denoise -> STT -> LLM -> TTS voice pipeline.

Public surface stays intentionally small; heavy dependencies (onnxruntime,
faster_whisper, kokoro_onnx, llama_cpp, sounddevice) are imported lazily inside
the stage implementations so that `import aivoice` and the test-suite stay fast
and work on machines without audio hardware.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

from .config import Config, load_config

# The installed distribution metadata (pyproject) is the single source of truth,
# so `aivoice --version` can never drift from the built artifact. The fallback
# only applies to an uninstalled source checkout.
try:
    __version__ = _dist_version("aivoice")
except (PackageNotFoundError, ValueError):  # pragma: no cover - source checkout
    __version__ = "1.3.0"

__all__ = ["Config", "__version__", "load_config"]
