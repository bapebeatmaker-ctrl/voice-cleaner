import numpy as np

def _fft_filter(sig, low_hz, high_hz, sr):
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mask = np.ones_like(freqs, dtype=np.float32)
    if low_hz is not None:
        mask *= np.clip((freqs - low_hz * 0.75) / (low_hz * 0.5 + 1e-6), 0.0, 1.0) ** 2
    if high_hz is not None:
        mask *= np.clip((high_hz * 1.25 - freqs) / (high_hz * 0.5 + 1e-6), 0.0, 1.0) ** 2
    out = np.zeros_like(sig)
    for ch in range(sig.shape[1]):
        out[:, ch] = np.fft.irfft(np.fft.rfft(sig[:, ch]) * mask, n=n)
    return out

def _spectral_clean_and_eq(sig, sr, opts):
    n, hop, win_len = len(sig), 512, 1024
    win = np.hanning(win_len).astype(np.float32)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)

    eq = np.ones_like(freqs, dtype=np.float32)
    if opts.get("studio_eq", True):
        eq += 0.42 * np.exp(-0.5 * ((freqs - 175.0) / 70.0) ** 2)
        eq += 0.35 * np.exp(-0.5 * ((freqs - 4200.0) / 1300.0) ** 2)
        eq *= np.clip((16000.0 - freqs) / 3500.0, 0.25, 1.0)

    out = np.zeros_like(sig)
    norm_env = np.zeros(n + win_len, dtype=np.float32)
    pad = np.pad(sig, ((0, win_len), (0, 0)))
    st = 0.96 if opts.get("strong_denoise", False) else 0.86

    for ch in range(2):
        frames = np.array([pad[i:i + win_len, ch] * win for i in range(0, n, hop)], dtype=np.float32)
        spec = np.fft.rfft(frames, axis=1)
        mag = np.abs(spec)
        gain = np.ones_like(mag)
        if opts.get("denoise", True):
            noise = np.percentile(mag, 35, axis=0, keepdims=True)
            thresh = noise * (1.8 + st * 2.8)
            gain = np.clip((mag - thresh * st) / (mag + 1e-8), 0.03, 1.0) ** 1.6
        clean_frames = np.fft.irfft(spec * gain * eq[None, :], axis=1) * win
        acc = np.zeros(n + win_len, dtype=np.float32)
        for idx, i in enumerate(range(0, n, hop)):
            acc[i:i + win_len] += clean_frames[idx]
            if ch == 0:
                norm_env[i:i + win_len] += win ** 2
        out[:, ch] = acc[:n] / np.maximum(norm_env[:n], 1e-6)
    return out

def process_studio_voice(audio, sr, opts):
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])

    if opts.get("remove_music", False):
        mid = 0.5 * (x[:, 0] + x[:, 1])
        side = 0.5 * (x[:, 0] - x[:, 1])
        clean_mono = mid - 0.35 * np.abs(side) * np.sign(mid)
        x = np.column_stack([clean_mono, clean_mono])
        x = _fft_filter(x, 130.0, 7500.0, sr)
    elif opts.get("wind_cut", True):
        x = _fft_filter(x, 125.0, None, sr)

    x = _spectral_clean_and_eq(x, sr, opts)

    # Аккуратный быстрый де-эссер (без зависаний)
    if opts.get("deesser", True):
        sib = _fft_filter(x, 5800.0, 8800.0, sr)
        env = np.abs(sib)
        thresh = 0.065
        red = np.where(env > thresh, thresh / (env + 1e-6), 1.0)
        x = x - sib * (1.0 - np.clip(red, 0.55, 1.0))

    # Умный голосовой гейт + левелер (вычищает ветер в паузах в ноль, как Auphonic)
    if opts.get("leveler", True):
        win = max(1, int(sr * 0.12))
        kernel = np.ones(win, dtype=np.float32) / win
        rms = np.sqrt(np.convolve(np.mean(x ** 2, axis=1), kernel, mode="same") + 1e-9)
        speech_floor = np.percentile(rms, 30) * 1.65
        gate = np.clip((rms - speech_floor * 0.5) / (speech_floor + 1e-6), 0.04, 1.0) ** 1.5
        gain = np.clip(0.14 / np.maximum(rms, speech_floor), 0.5, 4.0) * gate
        x = np.tanh(x * gain[:, None] * 1.15) / np.tanh(1.15)

    return np.clip(x, -0.98, 0.98).astype(np.float32)
