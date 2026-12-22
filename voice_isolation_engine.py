"""Offline AI-изоляция речи (Inworld) + кристальный пост-этап всегда."""
import os
import sys
import threading
import numpy as np


def _bundle_env():
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    cache = os.path.join(base, "hf_cache")
    if os.path.isdir(cache):
        os.environ["HF_HOME"] = cache
        os.environ["HUGGINGFACE_HUB_CACHE"] = cache
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


_bundle_env()

try:
    import torch
    from inworld import voice_isolation
    HAS_VOICE_ISOLATOR = True
except Exception:
    torch = None
    voice_isolation = None
    HAS_VOICE_ISOLATOR = False

_MODEL = None
_LOCK = threading.Lock()


def _get_model(progress_cb=None):
    global _MODEL
    if not HAS_VOICE_ISOLATOR:
        raise RuntimeError("AI-модуль не установлен. Переустанови программу из последней сборки.")
    if _MODEL is None:
        with _LOCK:
            if _MODEL is None:
                if progress_cb:
                    progress_cb("Загрузка offline-модели Inworld AI…")
                try:
                    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
                except RuntimeError:
                    pass
                _MODEL = voice_isolation.VoiceIsolator(
                    "inworld/voice-isolator", mode="offline", device="cpu", precision="fp32")
    return _MODEL


def process_studio_voice(audio, sr, opts, progress_cb=None):
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim not in (1, 2) or x.size == 0:
        raise ValueError("Ожидается непустое моно/стерео аудио.")
    if not np.isfinite(x).all():
        raise ValueError("В аудио некорректные значения.")
    if not opts.get("denoise", True):
        return x.copy()

    model = _get_model(progress_cb)
    if progress_cb:
        progress_cb("Inworld AI: отделение речи от всех фоновых звуков…")
    cleaned = np.asarray(model.isolate(np.ascontiguousarray(x), int(sr)), dtype=np.float32).reshape(-1)
    if not np.isfinite(cleaned).all():
        raise RuntimeError("AI вернул некорректный сигнал.")
    if len(cleaned) < len(x):
        cleaned = np.pad(cleaned, (0, len(x) - len(cleaned)))
    else:
        cleaned = cleaned[:len(x)]

    from dsp_cleaner import crystal_post
    if progress_cb:
        progress_cb("Кристалл: всё кроме голоса — в ноль…")
    cleaned = crystal_post(cleaned, int(sr), opts, progress_cb).reshape(-1)

    if x.ndim == 2 and x.shape[1] > 1:
        cleaned = np.repeat(cleaned[:, None], x.shape[1], axis=1)
    peak = float(np.max(np.abs(cleaned))) if cleaned.size else 0.0
    if peak > 0.999:
        cleaned = cleaned * (0.999 / peak)
    return np.asarray(cleaned, dtype=np.float32)
