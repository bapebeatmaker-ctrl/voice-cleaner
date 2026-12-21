"""Compatibility shim. The old spectral noise gate is intentionally retired."""
from voice_isolation_engine import HAS_VOICE_ISOLATOR, process_studio_voice

HAS_DEEPFILTER = False
HAS_NOISEREDUCE = False
HAS_RNN = False

__all__ = [
    "HAS_VOICE_ISOLATOR",
    "process_studio_voice",
    "HAS_DEEPFILTER",
    "HAS_NOISEREDUCE",
    "HAS_RNN",
]
