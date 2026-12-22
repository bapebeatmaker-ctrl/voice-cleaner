"""VOICE CLEANER — media input/output.

Содержит:
- load_any_media: декодирование аудио/видео в 48 кГц float32
- save_clean_media: сохранение очищенного звука (WAV/MP3/FLAC, видео с заменой звука)
- prepare_for_isolator: подготовка входа для Inworld (48 кГц, моно, float32)
- restore_shape: возврат к исходной форме (моно/стерео)
"""
import os
import subprocess
import tempfile
import numpy as np

TARGET_SR = 48000

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")


# ---------------------------------------------------------------------------
# Подготовка входа для Inworld Voice Isolator
# ---------------------------------------------------------------------------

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
            energies = np.sum(x ** 2, axis=0)
            best = int(np.argmax(energies))
            x = x[:, best]
        else:
            x = x[:, 0]

    x = np.ascontiguousarray(x, dtype=np.float32)

    if int(sr) != TARGET_SR:
        x = _resample_linear(x, int(sr), TARGET_SR)
        sr = TARGET_SR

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


# ---------------------------------------------------------------------------
# Загрузка медиа
# ---------------------------------------------------------------------------

def _ffmpeg_decode(path: str):
    """Декодирует аудио/видео в 48 кГц стерео float32 через ffmpeg."""
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        exe, "-v", "error", "-i", path,
        "-vn", "-ac", "2", "-ar", str(TARGET_SR),
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore")[:500])
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size == 0:
        raise RuntimeError("ffmpeg вернул пустой аудиопоток.")
    audio = raw.reshape(-1, 2).copy()
    return audio, TARGET_SR


def load_any_media(path: str):
    """
    Загружает аудио или видео в 48 кГц float32.
    Возвращает (audio, sr), где audio — (N, 2) или (N,) float32.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()

    # Для WAV можно попробовать soundfile напрямую (быстрее)
    if ext == ".wav":
        try:
            import soundfile as sf
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            if sr != TARGET_SR:
                data = np.stack(
                    [_resample_linear(data[:, ch], sr, TARGET_SR) for ch in range(data.shape[1])],
                    axis=1,
                )
                sr = TARGET_SR
            return np.ascontiguousarray(data, dtype=np.float32), int(sr)
        except Exception:
            pass  # fallback на ffmpeg

    return _ffmpeg_decode(path)


# ---------------------------------------------------------------------------
# Сохранение
# ---------------------------------------------------------------------------

def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    if x.shape[1] == 1:
        return np.repeat(x, 2, axis=1)
    return x[:, :2]


def _write_wav(path: str, audio: np.ndarray, sr: int, subtype: str = "PCM_24"):
    import soundfile as sf
    sf.write(path, _ensure_stereo(audio), int(sr), subtype=subtype)


def _encode_with_ffmpeg(wav_path: str, out_path: str):
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".mp3":
        codec = ["-c:a", "libmp3lame", "-b:a", "320k"]
    elif ext == ".flac":
        codec = ["-c:a", "flac"]
    elif ext == ".ogg":
        codec = ["-c:a", "libvorbis", "-q:a", "7"]
    else:
        codec = ["-c:a", "pcm_s24le"]
    cmd = [exe, "-y", "-v", "error", "-i", wav_path] + codec + [out_path]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore")[:500])


def save_clean_media(orig_path: str, out_path: str, audio: np.ndarray, sr: int):
    """
    Сохраняет очищенный звук.
    - Если out_path — видео: заменяет звуковую дорожку в исходном видео.
    - Если out_path — аудио: пишет WAV/MP3/FLAC/OGG.
    """
    ext = os.path.splitext(out_path)[1].lower()

    if ext in VIDEO_EXTS:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as td:
            wav_path = os.path.join(td, "clean.wav")
            _write_wav(wav_path, audio, sr, subtype="PCM_24")
            cmd = [
                exe, "-y", "-v", "error",
                "-i", orig_path, "-i", wav_path,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                "-shortest", out_path,
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore")[:500])
        return

    if ext == ".wav":
        _write_wav(out_path, audio, sr, subtype="PCM_24")
        return

    with tempfile.TemporaryDirectory() as td:
        wav_path = os.path.join(td, "clean.wav")
        _write_wav(wav_path, audio, sr, subtype="PCM_24")
        _encode_with_ffmpeg(wav_path, out_path)
