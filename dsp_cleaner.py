import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

# --- Импорты с fallback ---
try:
    from df import enhance, init_df
    HAS_DEEPFILTER = True
except Exception:
    HAS_DEEPFILTER = False

try:
    import noisereduce as nr
    HAS_NOISEREDUCE = True
except Exception:
    HAS_NOISEREDUCE = False

try:
    from pyrnnoise import RNNoise
    HAS_RNN = True
except Exception:
    HAS_RNN = False

try:
    import pyloudnorm as pyln
    HAS_LOUDNORM = True
except Exception:
    HAS_LOUDNORM = False


def resample_audio(audio, orig_sr, target_sr):
    """Ресемплинг аудио до целевой частоты"""
    if orig_sr == target_sr:
        return audio
    if audio.ndim == 1:
        num_samples = int(len(audio) * target_sr / orig_sr)
        return signal.resample(audio, num_samples)
    else:
        num_samples = int(audio.shape[0] * target_sr / orig_sr)
        resampled = np.zeros((num_samples, audio.shape[1]), dtype=np.float32)
        for ch in range(audio.shape[1]):
            resampled[:, ch] = signal.resample(audio[:, ch], num_samples)
        return resampled


def highpass_filter(sig, cutoff_hz, sr, order=8):
    """High-pass фильтр для удаления гула и ветра"""
    nyq = sr / 2.0
    normalized_cutoff = cutoff_hz / nyq
    if normalized_cutoff >= 1.0:
        normalized_cutoff = 0.99
    b, a = signal.butter(order, normalized_cutoff, btype='high')
    if sig.ndim == 1:
        return signal.filtfilt(b, a, sig).astype(np.float32)
    out = np.zeros_like(sig)
    for ch in range(sig.shape[1]):
        out[:, ch] = signal.filtfilt(b, a, sig[:, ch])
    return out.astype(np.float32)


def lowpass_filter(sig, cutoff_hz, sr, order=8):
    """Low-pass фильтр для удаления высокочастотного шипения"""
    nyq = sr / 2.0
    normalized_cutoff = cutoff_hz / nyq
    if normalized_cutoff >= 1.0:
        normalized_cutoff = 0.99
    b, a = signal.butter(order, normalized_cutoff, btype='low')
    if sig.ndim == 1:
        return signal.filtfilt(b, a, sig).astype(np.float32)
    out = np.zeros_like(sig)
    for ch in range(sig.shape[1]):
        out[:, ch] = signal.filtfilt(b, a, sig[:, ch])
    return out.astype(np.float32)


def spectral_gate_denoise(sig, sr, strength=0.75):
    """Spectral gating через noisereduce - удаляет стационарный шум"""
    if not HAS_NOISEREDUCE:
        return sig
    
    if sig.ndim == 2:
        # Обрабатываем каждый канал отдельно
        out = np.zeros_like(sig)
        for ch in range(sig.shape[1]):
            try:
                out[:, ch] = nr.reduce_noise(
                    y=sig[:, ch],
                    sr=sr,
                    stationary=True,
                    prop_decrease=strength,
                    n_std_thresh_stationary=1.5,
                    time_constant_s=2.0
                )
            except Exception:
                out[:, ch] = sig[:, ch]
        return out.astype(np.float32)
    else:
        try:
            return nr.reduce_noise(
                y=sig,
                sr=sr,
                stationary=True,
                prop_decrease=strength,
                n_std_thresh_stationary=1.5,
                time_constant_s=2.0
            ).astype(np.float32)
        except Exception:
            return sig


def deepfilter_denoise(sig, sr):
    """DeepFilterNet - нейросетевое шумоподавление (лучшее качество)"""
    if not HAS_DEEPFILTER:
        return sig
    
    # DeepFilterNet требует 48kHz
    if sr != 48000:
        sig_48k = resample_audio(sig, sr, 48000)
    else:
        sig_48k = sig.copy()
    
    # DeepFilterNet работает с float32 tensor
    try:
        import torch
        
        model, df_state, _ = init_df()
        
        if sig_48k.ndim == 1:
            audio_tensor = torch.from_numpy(sig_48k).float().unsqueeze(0)
        else:
            # Mono для DeepFilterNet
            mono = np.mean(sig_48k, axis=1)
            audio_tensor = torch.from_numpy(mono).float().unsqueeze(0)
        
        enhanced = enhance(model, df_state, audio_tensor)
        result = enhanced.squeeze().numpy()
        
        if sr != 48000:
            result = resample_audio(result, 48000, sr)
        
        # Возвращаем в стерео если нужно
        if sig.ndim == 2:
            result = np.column_stack([result, result])
        
        return result.astype(np.float32)
    except Exception as e:
        print(f"DeepFilterNet error: {e}")
        return sig


def rnnoise_denoise(sig, sr):
    """RNNoise - быстрое нейросетевое шумоподавление"""
    if not HAS_RNN or sr != 48000:
        return sig
    
    try:
        denoiser = RNNoise(sample_rate=48000)
        pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
        
        if sig.ndim == 1:
            pcm = pcm.reshape(1, -1)
        
        out_chunks = [chunk[1] for chunk in denoiser.denoise_chunk(pcm.T)]
        if out_chunks:
            rnn_out = np.concatenate(out_chunks, axis=1).T.astype(np.float32) / 32767.0
            if sig.ndim == 1:
                rnn_out = rnn_out.flatten()
            L = min(len(sig), len(rnn_out))
            return rnn_out[:L] if sig.ndim == 1 else rnn_out[:L]
    except Exception:
        pass
    return sig


def adaptive_wiener(sig, sr, strength=0.5):
    """Адаптивный Wiener фильтр с мягким подавлением"""
    n_frames = max(1, len(sig) // 512)
    win_len = min(2048, len(sig) // max(1, n_frames // 4))
    win_len = max(512, win_len)
    hop = win_len // 4
    
    win = np.hanning(win_len).astype(np.float32)
    n = len(sig) if sig.ndim == 1 else sig.shape[0]
    
    if sig.ndim == 1:
        sig = sig.reshape(-1, 1)
    
    n_channels = sig.shape[1]
    out = np.zeros_like(sig)
    
    for ch in range(n_channels):
        padded = np.pad(sig[:, ch], (0, win_len))
        frames = [padded[i:i+win_len] * win for i in range(0, n, hop)]
        if not frames:
            out[:, ch] = sig[:, ch]
            continue
            
        frames = np.array(frames, dtype=np.float32)
        spec = np.fft.rfft(frames, axis=1)
        mag = np.abs(spec)
        
        # Оценка шума по нижнему перцентилю
        noise_floor = np.percentile(mag, 10, axis=0, keepdims=True)
        
        # SNR и gain с мягким порогом
        snr = np.maximum(0, (mag - noise_floor) / (noise_floor + 1e-8))
        gain = snr / (snr + strength)
        
        # Сглаживание gain во времени
        for t in range(1, len(gain)):
            gain[t] = 0.85 * gain[t-1] + 0.15 * gain[t]
        
        # Применяем gain
        clean_spec = spec * gain
        clean_frames = np.fft.irfft(clean_spec, n=win_len, axis=1) * win
        
        # Overlap-add
        acc = np.zeros(n + win_len, dtype=np.float32)
        norm = np.zeros(n + win_len, dtype=np.float32)
        for idx, i in enumerate(range(0, n, hop)):
            if idx < len(clean_frames):
                acc[i:i+win_len] += clean_frames[idx]
                norm[i:i+win_len] += win ** 2
        
        out[:, ch] = acc[:n] / np.maximum(norm[:n], 1e-6)
    
    if n_channels == 1:
        return out.flatten().astype(np.float32)
    return out.astype(np.float32)


def deesser(sig, sr, threshold=0.04, reduction=0.5):
    """De-esser для удаления свистящих звуков"""
    # Выделяем сибилянты (6-10 kHz)
    sib_band = highpass_filter(sig, 6000, sr, order=4)
    sib_band = lowpass_filter(sib_band, 10000, sr, order=4)
    
    # envelope detection
    env = np.abs(sib_band)
    if sig.ndim == 2:
        env = np.mean(env, axis=1)
    
    # Smooth envelope
    smooth_len = int(sr * 0.005)
    if smooth_len > 1:
        env = uniform_filter1d(env, size=smooth_len)
    
    # Gain reduction где envelope выше порога
    gain = np.where(env > threshold, 1.0 - reduction * (env - threshold) / (threshold + 1e-8), 1.0)
    gain = np.clip(gain, 0.3, 1.0)
    
    if sig.ndim == 2:
        gain = gain[:, np.newaxis]
    
    return (sig * gain).astype(np.float32)


def studio_eq(sig, sr):
    """Эмуляция студийного микрофона - лёгкий подъём presence и warmth"""
    n = len(sig) if sig.ndim == 1 else sig.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0/sr)
    
    # Warmth (150-250 Hz) + Presence (3-5 kHz) + Air (10-12 kHz)
    eq = np.ones_like(freqs)
    eq += 0.15 * np.exp(-0.5 * ((freqs - 200.0) / 80.0) ** 2)  # warmth
    eq += 0.20 * np.exp(-0.5 * ((freqs - 4000.0) / 1500.0) ** 2)  # presence
    eq += 0.10 * np.exp(-0.5 * ((freqs - 11000.0) / 2000.0) ** 2)  # air
    
    if sig.ndim == 1:
        spec = np.fft.rfft(sig)
        return np.fft.irfft(spec * eq, n=n).astype(np.float32)
    
    out = np.zeros_like(sig)
    for ch in range(sig.shape[1]):
        spec = np.fft.rfft(sig[:, ch])
        out[:, ch] = np.fft.irfft(spec * eq, n=n)
    return out.astype(np.float32)


def normalize_lufs(sig, sr, target_lufs=-16.0):
    """Нормализация громкости по стандарту LUFS"""
    if HAS_LOUDNORM:
        try:
            meter = pyln.Meter(sr)
            if sig.ndim == 1:
                loudness = meter.integrated_loudness(sig)
            else:
                loudness = meter.integrated_loudness(sig)
            
            if np.isinf(loudness):
                return sig
            
            gain_db = target_lufs - loudness
            gain_linear = 10 ** (gain_db / 20.0)
            return (sig * gain_linear).astype(np.float32)
        except Exception:
            pass
    
    # Fallback: simple RMS normalization
    rms = np.sqrt(np.mean(sig ** 2))
    if rms > 0:
        target_rms = 0.15  # ~-16 dBFS
        gain = target_rms / rms
        gain = np.clip(gain, 0.5, 4.0)
        return (sig * gain).astype(np.float32)
    return sig


def soft_clip(sig, threshold=0.95):
    """Мягкий клиппинг для предотвращения перегруза"""
    return np.tanh(sig / threshold) * threshold


def process_studio_voice(audio, sr, opts):
    """
    Главная функция обработки голоса.
    Цепочка: HPF -> Denoise -> DeEsser -> EQ -> Normalize -> Clip
    """
    x = np.asarray(audio, dtype=np.float32)
    
    # Моно -> Стерео
    if x.ndim == 1:
        x = np.column_stack([x, x])
    
    # Ресемплинг до 48kHz для нейросетей
    orig_sr = sr
    target_sr = 48000
    if sr != target_sr:
        x = resample_audio(x, sr, target_sr)
        sr = target_sr
    
    # 1. High-pass filter (удаление гула, ветра, топота)
    if opts.get("wind_cut", True):
        cutoff = 120 if opts.get("strong_denoise", False) else 80
        x = highpass_filter(x, cutoff, sr)
    
    # 2. Удаление музыки (mid-side processing)
    if opts.get("remove_music", False):
        mid = 0.5 * (x[:, 0] + x[:, 1])
        side = 0.5 * (x[:, 0] - x[:, 1])
        # Подавляем side (где обычно музыка)
        side *= 0.3
        x = np.column_stack([mid + side, mid - side])
    
    # 3. Нейросетевое шумоподавление
    if opts.get("denoise", True):
        # Приоритет: DeepFilterNet > RNNoise > noisereduce
        if HAS_DEEPFILTER:
            x = deepfilter_denoise(x, sr)
        elif HAS_RNN and sr == 48000:
            x = rnnoise_denoise(x, sr)
        
        # Дополнительный spectral gating
        if HAS_NOISEREDUCE:
            strength = 0.85 if opts.get("strong_denoise", False) else 0.65
            x = spectral_gate_denoise(x, sr, strength=strength)
    
    # 4. Wiener фильтр (финальная полировка)
    if opts.get("denoise", True):
        wiener_strength = 0.4 if opts.get("strong_denoise", False) else 0.25
        x = adaptive_wiener(x, sr, strength=wiener_strength)
    
    # 5. De-esser
    if opts.get("deesser", True):
        x = deesser(x, sr, threshold=0.035, reduction=0.45)
    
    # 6. Studio EQ
    if opts.get("studio_eq", True):
        x = studio_eq(x, sr)
    
    # 7. Нормализация громкости
    if opts.get("leveler", True):
        x = normalize_lufs(x, sr, target_lufs=-16.0)
    
    # 8. Soft clip
    x = soft_clip(x, threshold=0.95)
    
    # Ресемплинг обратно если нужно
    if orig_sr != target_sr:
        x = resample_audio(x, target_sr, orig_sr)
    
    return np.clip(x, -0.99, 0.99).astype(np.float32)
