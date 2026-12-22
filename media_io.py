"""VOICE CLEANER — media input/output.

Подготовка аудио для Inworld Voice Isolator:
- ресемплинг в 48 кГц
- моно (или выбор одного канала для стерео с разнесёнными микрофонами)
- float32
"""
import numpy as np


TARGET_SR = 48000


def _resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Простой линейный ресемплинг. Для 48кГц-входа не вызывается."""
    if sr_in == sr_out:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    if n_out <= 0:
        return x
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def prepare_for_isolator(audio, sr):
    """
    Приводит аудио к формату, который ждёт Inworld Voice Isolator:
    48 кГц, моно, float32.

    Для стерео с разнесёнными микрофонами усреднение каналов создаёт
    гребенчатый фильтр. Поэтому берём канал с большей энергией, а не среднее.
    """
    x = np.asarray(audio, dtype=np.float32)

    if x.ndim == 2:
        if x.shape[1] > 1:
            # Выбор канала с большей энергией вместо усреднения
            energies = np.sum(x ** 2, axis=0)
            best = int(np.argmax(energies))
            x = x[:, best]
        else:
            x = x[:, 0]

    x = np.ascontiguousarray(x, dtype=np.float32)

    if int(sr) != TARGET_SR:
        x = _resample_linear(x, int(sr), TARGET_SR)
        sr = TARGET_SR

    # Защита от NaN/Inf
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    return x, int(sr)


def restore_shape(cleaned_mono: np.ndarray, original_audio) -> np.ndarray:
    """
    Возвращает результату ту же форму, что была у исходного аудио
    (моно или стерео), чтобы плеер и экспортёр видео не сломались.
    """
    orig = np.asarray(original_audio)
    cleaned = np.asarray(cleaned_mono, dtype=np.float32).reshape(-1)

    if orig.ndim == 2 and orig.shape[1] > 1:
        return np.repeat(cleaned[:, None], orig.shape[1], axis=1)
    return cleaned


def save_wav(path: str, audio: np.ndarray, sr: int):
    """Сохранение в float32 WAV без потери качества."""
    try:
        import soundfile as sf
        sf.write(path, np.asarray(audio, dtype=np.float32), int(sr), subtype="FLOAT")
    except Exception:
        # Fallback на scipy, если soundfile недоступен
        from scipy.io import wavfile
        wavfile.write(path, int(sr), np.asarray(audio, dtype=np.float32))
