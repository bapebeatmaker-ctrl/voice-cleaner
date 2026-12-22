"""VOICE CLEANER — лёгкая постобработка после Inworld Voice Isolator.

Inworld уже удалил шум. Здесь НЕЛЬЗЯ делать:
- оценку шума (noise estimation)
- спектральное вычитание (spectral subtraction)
- шумовой гейт (noise gate)

Всё это срежет дыхание, тихие согласные и окончания слов.
Здесь только:
- мягкий лимитер (true peak <= -1 dBFS)
- лёгкая компрессия (поднять тихие согласные на 2-3 дБ)
"""
import numpy as np


def post_process(voice: np.ndarray, sr: int = 48000) -> np.ndarray:
    """
    Лёгкая постобработка очищенного голоса.
    Не делает шумоподавление — Inworld уже это сделал.
    """
    x = np.asarray(voice, dtype=np.float32).copy()
    if x.size == 0:
        return x

    # 1. Мягкая компрессия: поднять тихие согласные, не трогая громкие
    # Порог -18 dBFS, ratio 2:1 — консервативно, чтобы не «сплющить» динамику
    threshold = 10 ** (-18.0 / 20.0)  # ~0.126
    ratio = 2.0
    abs_x = np.abs(x)
    above = abs_x > threshold
    if np.any(above):
        compressed = threshold + (abs_x[above] - threshold) / ratio
        x[above] = np.sign(x[above]) * compressed

    # 2. Мягкий лимитер: true peak <= -1 dBFS (~0.891)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    limit = 10 ** (-1.0 / 20.0)  # ~0.891
    if peak > limit:
        x = x * (limit / peak)

    # 3. Защита от NaN/Inf
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    return x.astype(np.float32)


def clean_audio(audio, sr, opts=None, progress_cb=None):
    """
    Совместимая обёртка для cleaner_app.py.
    Принимает моно или стерео, возвращает ту же форму.
    """
    opts = opts or {}
    x = np.asarray(audio, dtype=np.float32)

    if progress_cb:
        progress_cb("Постобработка: лёгкая компрессия и лимитер…")

    if x.ndim == 2:
        # Обрабатываем каждый канал отдельно, чтобы не смешивать фазу
        out = np.empty_like(x, dtype=np.float32)
        for ch in range(x.shape[1]):
            out[:, ch] = post_process(x[:, ch], sr)
        result = out
    else:
        result = post_process(x, sr)

    if progress_cb:
        progress_cb("Постобработка завершена.")

    return result
