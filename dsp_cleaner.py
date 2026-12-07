import numpy as np
from scipy.signal import butter, sosfilt, stft, istft

def _filter(data, cutoff, btype, sr, order=4):
    nyq = 0.5 * sr
    norm = np.clip(cutoff / nyq, 0.001, 0.99)
    sos = butter(order, norm, btype=btype, output="sos")
    return sosfilt(sos, data, axis=0)

def _peaking_eq(data, freq, gain_db, q, sr):
    w0 = 2.0 * np.pi * freq / sr
    alpha = np.sin(w0) / (2.0 * q)
    A = 10.0 ** (gain_db / 40.0)
    b0, b1, b2 = 1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A
    a0, a1, a2 = 1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
    return sosfilt(sos, data, axis=0)

def _fast_spectral_denoise(sig, sr, strength=0.82):
    out = np.zeros_like(sig)
    for ch in range(sig.shape[1]):
        _, _, Zxx = stft(sig[:, ch], fs=sr, nperseg=1024, noverlap=768)
        mag = np.abs(Zxx)
        phase = np.angle(Zxx)
        noise_floor = np.percentile(mag, 22, axis=1, keepdims=True)
        thresh = noise_floor * (1.6 + strength * 2.4)
        gain = np.clip((mag - thresh * strength) / (mag + 1e-8), 1.0 - strength, 1.0)
        gain = np.power(gain, 1.35)
        _, rec = istft(mag * gain * np.exp(1j * phase), fs=sr, nperseg=1024, noverlap=768)
        L = min(len(sig), len(rec))
        out[:L, ch] = rec[:L]
    return out

def process_studio_voice(audio, sr, opts):
    x = audio.astype(np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])

    if opts.get("remove_music", False):
        mid = 0.5 * (x[:, 0] + x[:, 1])
        side = 0.5 * (x[:, 0] - x[:, 1])
        clean_mono = mid - 0.35 * np.abs(side) * np.sign(mid)
        x = np.column_stack([clean_mono, clean_mono])
        x = _filter(x, 120.0, "high", sr, order=4)
        x = _filter(x, 7500.0, "low", sr, order=4)

    if opts.get("wind_cut", True):
        x = _filter(x, 95.0, "high", sr, order=6)

    if opts.get("denoise", True):
        st = 0.94 if opts.get("strong_denoise", False) else 0.78
        x = _fast_spectral_denoise(x, sr, strength=st)

    if opts.get("deesser", True):
        sib = _filter(x, [5200.0, 8800.0], "band", sr, order=2)
        env = np.abs(sib)
        thresh = 0.045
        gain_red = np.where(env > thresh, thresh / (env + 1e-6), 1.0)
        x = x - sib * (1.0 - np.clip(gain_red, 0.25, 1.0))

    if opts.get("studio_eq", True):
        x = _peaking_eq(x, 180.0, 3.2, 1.2, sr)
        x = _peaking_eq(x, 4500.0, 2.8, 1.4, sr)
        x = _filter(x, 14500.0, "low", sr, order=2)

    if opts.get("leveler", True):
        win = max(1, int(sr * 0.15))
        kernel = np.ones(win, dtype=np.float32) / win
        rms = np.sqrt(np.convolve(np.mean(x ** 2, axis=1), kernel, mode="same") + 1e-8)
        gain = np.clip(0.14 / rms, 0.4, 4.5)[:, None]
        x = np.tanh(x * gain * 1.15) / np.tanh(1.15)

    return np.clip(x, -0.98, 0.98).astype(np.float32)
