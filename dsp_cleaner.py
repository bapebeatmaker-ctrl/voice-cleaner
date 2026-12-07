import numpy as np

try:
    from pyrnnoise import RNNoise
    HAS_RNN = True
except Exception:
    HAS_RNN = False

def _fft_filter(sig, low_hz, high_hz, sr):
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mask = np.ones_like(freqs, dtype=np.float32)
    if low_hz is not None:
        mask *= 1.0 / np.sqrt(1.0 + (low_hz / (freqs + 1e-6)) ** 8)
    if high_hz is not None:
        mask *= 1.0 / np.sqrt(1.0 + (freqs / (high_hz + 1e-6)) ** 8)
    out = np.zeros_like(sig)
    for ch in range(sig.shape[1]):
        out[:, ch] = np.fft.irfft(np.fft.rfft(sig[:, ch]) * mask, n=n)
    return out

def _smooth_wiener(sig, strength=0.65):
    n, win_len, hop = len(sig), 2048, 512
    win = np.hanning(win_len).astype(np.float32)
    out = np.zeros_like(sig)
    norm_env = np.zeros(n + win_len, dtype=np.float32)
    pad = np.pad(sig, ((0, win_len), (0, 0)))

    for ch in range(2):
        frames = np.array([pad[i:i + win_len, ch] * win for i in range(0, n, hop)], dtype=np.float32)
        spec = np.fft.rfft(frames, axis=1)
        mag = np.abs(spec)
        noise = np.percentile(mag, 15, axis=0, keepdims=True)
        snr = np.maximum(0.0, (mag ** 2 - (noise * (1.1 + strength)) ** 2) / (mag ** 2 + 1e-8))
        gain = np.maximum(1.0 - strength * 0.85, snr)
        for t in range(1, len(gain)):
            gain[t] = 0.78 * gain[t - 1] + 0.22 * gain[t]
        clean = np.fft.irfft(spec * gain, axis=1) * win
        acc = np.zeros(n + win_len, dtype=np.float32)
        for idx, i in enumerate(range(0, n, hop)):
            acc[i:i + win_len] += clean[idx]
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
        x = np.column_stack([mid, mid])
        x = _fft_filter(x, 110.0, 9000.0, sr)
    elif opts.get("wind_cut", True):
        x = _fft_filter(x, 100.0, None, sr)

    if opts.get("denoise", True):
        st = 0.90 if opts.get("strong_denoise", False) else 0.70
        if HAS_RNN and sr == 48000:
            denoiser = RNNoise(sample_rate=48000)
            pcm = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)
            out_chunks = [chunk[1] for chunk in denoiser.denoise_chunk(pcm.T)]
            if out_chunks:
                rnn_out = np.concatenate(out_chunks, axis=1).T.astype(np.float32) / 32767.0
                L = min(len(x), len(rnn_out))
                x[:L] = x[:L] * (1.0 - st) + rnn_out[:L] * st
        x = _smooth_wiener(x, strength=st * 0.55)

    if opts.get("studio_eq", True):
        freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
        eq = 1.0 + 0.25 * np.exp(-0.5 * ((freqs - 165.0) / 65.0) ** 2) + 0.22 * np.exp(-0.5 * ((freqs - 4800.0) / 1600.0) ** 2)
        for ch in range(2):
            x[:, ch] = np.fft.irfft(np.fft.rfft(x[:, ch]) * eq, n=len(x))

    if opts.get("deesser", True):
        sib = _fft_filter(x, 6000.0, 9500.0, sr)
        red = np.where(np.abs(sib) > 0.06, 0.06 / (np.abs(sib) + 1e-6), 1.0)
        x = x - sib * (1.0 - np.clip(red, 0.65, 1.0))

    if opts.get("leveler", True):
        win = max(1, int(sr * 0.25))
        rms = np.sqrt(np.convolve(np.mean(x ** 2, axis=1), np.ones(win, dtype=np.float32) / win, mode="same") + 1e-8)
        gain = np.clip(0.13 / np.maximum(rms, 0.015), 0.6, 3.0)[:, None]
        x = np.tanh(x * gain * 1.06) / np.tanh(1.06)

    return np.clip(x, -0.98, 0.98).astype(np.float32)
