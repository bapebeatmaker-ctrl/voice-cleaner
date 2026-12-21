"""VOICE CLEANER — offline neural voice isolation.

Uses Inworld Voice Isolator v1 as the primary speech/background separator.
No VAD noise gate, no learned noise-print subtraction, and no spectral gate:
those methods can reopen the background exactly when speech starts.
"""
import os
import threading
import numpy as np

try:
    import torch
    from inworld import voice_isolation
    HAS_VOICE_ISOLATOR = True
except Exception:
    torch = None
    voice_isolation = None
    HAS_VOICE_ISOLATOR = False

_MODEL = None
_MODEL_LOCK = threading.Lock()


def _get_model(progress_cb=None):
    """Load the pinned offline model once; its weights are cached by Hugging Face."""
    global _MODEL
    if not HAS_VOICE_ISOLATOR:
        raise RuntimeError(
            "Не установлен Inworld Voice Isolator. "
            "Переустанови программу из последней сборки."
        )
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                if progress_cb:
                    progress_cb(
                        "Первый запуск: загрузка модели Inworld AI. "
                        "Нужен интернет; следующие запуски используют кэш."
                    )
                try:
                    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
                except RuntimeError:
                    pass
                _MODEL = voice_isolation.VoiceIsolator(
                    "inworld/voice-isolator",
                    mode="offline",
                    device="cpu",
                    precision="fp32",
                    offline_passes=2,
                )
    return _MODEL


def process_studio_voice(audio, sr, opts, progress_cb=None):
    """Remove non-speech background with the offline, high-quality AI model."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim not in (1, 2):
        raise ValueError("Ожидается моно или стерео аудио.")
    if x.size == 0:
        raise ValueError("Аудиофайл пуст.")
    if not np.isfinite(x).all():
        raise ValueError("В аудиофайле обнаружены некорректные значения.")

    if not opts.get("denoise", True):
        return x.copy()

    model = _get_model(progress_cb)
    model.offline_passes = 2 if opts.get("strong_denoise", True) else 1

    if progress_cb:
        progress_cb(
            "Inworld AI: отделение человеческой речи от шума, "
            "техники, транспорта, музыки и других фоновых звуков…"
        )

    # Mono downmix is performed by the upstream model. Shorter overlapping
    # windows reduce peak RAM on ordinary Windows PCs.
    cleaned = model.isolate(
        np.ascontiguousarray(x),
        int(sr),
        chunk_seconds=4.0,
        overlap_seconds=1.0,
    )
    cleaned = np.asarray(cleaned, dtype=np.float32).reshape(-1)

    if not np.isfinite(cleaned).all():
        raise RuntimeError("AI вернул некорректный аудиосигнал.")
    if len(cleaned) < len(x):
        cleaned = np.pad(cleaned, (0, len(x) - len(cleaned)))
    elif len(cleaned) > len(x):
        cleaned = cleaned[:len(x)]

    # Return stereo-shaped audio for the existing player and video exporter.
    if x.ndim == 2 and x.shape[1] > 1:
        cleaned = np.repeat(cleaned[:, None], x.shape[1], axis=1)

    peak = float(np.max(np.abs(cleaned))) if cleaned.size else 0.0
    if peak > 0.999:
        cleaned = cleaned * (0.999 / peak)

    if progress_cb:
        progress_cb("AI-изоляция завершена. Фоновый шумовой гейт не применяется.")
    return np.asarray(cleaned, dtype=np.float32)
