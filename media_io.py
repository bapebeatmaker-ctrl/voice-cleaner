import os
import tempfile
import subprocess
import soundfile as sf
import imageio_ffmpeg

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")

def load_any_media(path):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_wav = tempfile.mktemp(suffix=".wav")
    cmd = [ffmpeg, "-y", "-i", path, "-vn", "-ac", "2", "-ar", "44100", "-acodec", "pcm_f32le", tmp_wav]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, check=True)
    data, sr = sf.read(tmp_wav, dtype="float32")
    try:
        os.remove(tmp_wav)
    except OSError:
        pass
    return data, sr

def save_clean_media(orig_path, out_path, clean_audio, sr):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_wav = tempfile.mktemp(suffix=".wav")
    sf.write(tmp_wav, clean_audio, sr, subtype="PCM_24")

    is_video = orig_path.lower().endswith(VIDEO_EXTS) and out_path.lower().endswith(VIDEO_EXTS)
    if is_video:
        cmd = [ffmpeg, "-y", "-i", orig_path, "-i", tmp_wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
               "-map", "0:v:0", "-map", "1:a:0", "-shortest", out_path]
    elif out_path.lower().endswith(".mp3"):
        cmd = [ffmpeg, "-y", "-i", tmp_wav, "-c:a", "libmp3lame", "-b:a", "320k", out_path]
    else:
        cmd = [ffmpeg, "-y", "-i", tmp_wav, "-c:a", "pcm_s24le", out_path]

    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, check=True)
    try:
        os.remove(tmp_wav)
    except OSError:
        pass
