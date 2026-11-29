"""AIVoice: real-time denoise -> STT -> LLM -> TTS voice pipeline.

Public surface stays intentionally small; heavy dependencies (onnxruntime,
faster_whisper, kokoro_onnx, llama_cpp, sounddevice) are imported lazily inside
the stage implementations so that `import aivoice` and the test-suite stay fast
and work on machines without audio hardware.
"""

__version__ = "1.0.0"

from .config import Config, load_config

__all__ = ["Config", "__version__", "load_config"]
