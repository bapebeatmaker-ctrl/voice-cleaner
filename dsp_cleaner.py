"""VOICE CLEANER DSP: профессиональная цепочка очистки голоса.
MMSE-LSA (Ephraim-Malah) + minimum-statistics noise tracking, HPF SOS,
hum-нотчи, Remove Music (stationary-median + VAD), De-Esser по полосе,
Studio EQ (RBJ биквады), BS.1770-4 gated LUFS + true-peak limiter.
Только numpy/scipy.signal/scipy.ndimage: без torch, без моделей, без сети,
без scipy.special (E1 считается собственным векторным алгоритмом).
"""
import numpy as np
from scipy import signal
from scipy.fft import rfft, irfft
from scipy.ndimage import uniform_filter1d, minimum_filter1d, maximum_filter1d

# Флаги для статуса в UI (движок теперь собственный спектральный).
HAS_DEEPFILTER = False
HAS_RNN = False
HAS_NOISEREDUCE = True

SR = 48000
N_FFT = 1024
HOP = 256
BLOCK = 20 * SR
_WIN = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
_EULER = 0.5772156649015329


def _e1(x):
    """Экспоненциальный интеграл E1(x), векторно, без scipy.special."""
    x = np.asarray(x, dtype=np.float64)
    x = np.maximum(x, 1e-12)
    out = np.empty_like(x)
    small = x <= 1.0
    xs = x[small]
    if xs.size:
        acc = np.zeros_like(xs)
        fact = 1.0
        pw = np.ones_like(xs)
        for k in range(1, 26):
            fact *= k
            pw = pw * (-xs)
            acc += pw / (k * fact)
        out[small] = -_EULER - np.log(xs) - acc
    xb = x[~small]
    if xb.size:
        num = xb * xb + 2.334733 * xb + 0.250621
        den = xb * xb + 3.330657 * xb + 1.681534
        out[~small] = np.exp(-xb) / xb * (num / den)
    return out


def _sos_highpass(cutoff, sr, order=2):
    return signal.butter(order, cutoff / (sr / 2.0), btype="high", output="sos")


def _sos_notch(freq, sr, q=35.0):
    b, a = signal.iirnotch(freq, q, fs=sr)
    return signal.tf2sos(b, a)


def _biquad_peaking(f0, db, q, sr):
    A = 10 ** (db / 40.0)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    b0 = 1 + alpha * A
    b1 = -2 * np.cos(w0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _biquad_shelf(f0, db, sr, kind="high", q=0.707):
    A = 10 ** (db / 40.0)
    w0 = 2 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    if kind == "high":
        b0 = A * ((A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * cw)
        b2 = A * ((A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * alpha)
        a0 = (A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * alpha
        a1 = 2 * ((A - 1) - (A + 1) * cw)
        a2 = (A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * alpha
    else:
        b0 = A * ((A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * alpha)
        b1 = 2 * A * ((A - 1) - (A + 1) * cw)
        b2 = A * ((A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * alpha)
        a0 = (A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * alpha
        a1 = -2 * ((A - 1) + (A + 1) * cw)
        a2 = (A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _filt(sos, x):
    if x.ndim == 1:
        return signal.sosfiltfilt(sos, x).astype(np.float32)
    return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)


def _stft_frames(x):
    pad = np.pad(x, (N_FFT, N_FFT))
    views = np.lib.stride_tricks.sliding_window_view(pad, N_FFT)[::HOP]
    return (views * _WIN).astype(np.float32)


def _noise_psd(mag2):
    smooth = uniform_filter1d(mag2, size=9, axis=0, mode="nearest")
    win_frames = max(8, int(1.5 * SR / HOP))
    floor = minimum_filter1d(smooth, size=win_frames, axis=0, mode="nearest")
    return floor * 1.9 + 1e-12


def _lsa_gain(mag2, noise, state, floor):
    post = mag2 / noise
    alpha = 0.92
    xi = alpha * (state["g"] ** 2) * state["post"] + (1 - alpha) * np.maximum(post - 1.0, 0.0)
    xi = np.maximum(xi, 1e-6)
    v = np.clip(xi / (1.0 + xi) * post, 1e-6, 60.0)
    g = (xi / (1.0 + xi)) * np.exp(0.5 * _e1(v))
    g = np.clip(g, floor, 1.0).astype(np.float32)
    g = uniform_filter1d(g, size=3, axis=1, mode="nearest")
    g = signal.lfilter([0.35], [1.0, -0.65], g, axis=0).astype(np.float32)
    state["g"] = g[-1].copy()
    state["post"] = post[-1].copy()
    return g


def _music_gain(mag2, vad, freqs):
    med = np.median(mag2, axis=0, keepdims=True) * 1.25 + 1e-12
    post_m = mag2 / med
    gm = np.sqrt(np.clip((post_m - 1.0) / (post_m + 0.5), 0.0, 1.0))
    voice_band = ((freqs >= 250) & (freqs <= 4500)).astype(np.float32)
    protect = vad[:, None] * 0.85 * voice_band[None, :]
    return np.clip(gm + protect, 0.0, 1.0).astype(np.float32)


def _deess_gain(mag2, freqs):
    band = (freqs >= 5000) & (freqs <= 9000)
    if not band.any():
        return None, None
    env = np.sqrt(np.maximum(mag2[:, band].sum(axis=1), 1e-12))
    thr = np.percentile(env, 75) * 1.15 + 1e-9
    red_db = -np.minimum(9.0, 6.0 * np.maximum(0.0, env / thr - 1.0))
    red_db = signal.lfilter([0.25], [1.0, -0.75], red_db, axis=0)
    g = (10 ** (red_db / 20.0)).astype(np.float32)
    mask = np.zeros_like(freqs)
    mask[band] = 1.0
    edge = (freqs >= 4200) & (freqs < 5000)
    mask[edge] = 0.5 * (1 - np.cos(np.pi * (freqs[edge] - 4200) / 800))
    edge2 = (freqs > 9000) & (freqs <= 10200)
    mask[edge2] = 0.5 * (1 + np.cos(np.pi * (freqs[edge2] - 9000) / 1200))
    return g, mask.astype(np.float32)


def _denoise_channel(x, opts, state):
    n = len(x)
    acc = np.zeros(n + N_FFT, dtype=np.float32)
    norm = np.zeros(n + N_FFT, dtype=np.float32)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR).astype(np.float32)
    floor = 0.05 if opts.get("strong_denoise") else 0.12
    do_music = bool(opts.get("remove_music"))
    do_deess = bool(opts.get("deesser"))
    win2 = _WIN ** 2
    for start in range(0, n, BLOCK):
        seg = x[max(0, start - N_FFT):min(n, start + BLOCK + N_FFT)]
        off = start - max(0, start - N_FFT)
        frames = _stft_frames(seg)
        spec = rfft(frames, axis=1, workers=-1)
        mag2 = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        noise = _noise_psd(mag2)
        g = _lsa_gain(mag2, noise, state, floor)
        band_e = mag2[:, (freqs >= 300) & (freqs <= 3400)].sum(axis=1)
        vad = np.clip(band_e / (mag2.sum(axis=1) + 1e-9) * 2.0, 0.0, 1.0).astype(np.float32)
        if do_music:
            g = g * _music_gain(mag2, vad, freqs)
        if do_deess:
            gd, mask = _deess_gain(mag2, freqs)
            if gd is not None:
                g = g * (1.0 - mask[None, :] * (1.0 - gd[:, None]))
        spec = spec * g
        rec = irfft(spec, n=N_FFT, axis=1, workers=-1).astype(np.float32) * _WIN
        base = start - off
        for i in range(rec.shape[0]):
            p = base + i * HOP
            if p < 0 or p + N_FFT > acc.shape[0]:
                continue
            acc[p:p + N_FFT] += rec[i]
            norm[p:p + N_FFT] += win2
    out = acc[:n] / np.maximum(norm[:n], 1e-6)
    return out.astype(np.float32)


def _k_weight_sos(sr):
    shelf = _biquad_shelf(1681.974, 3.999, sr, "high", 0.707)
    hp = signal.butter(2, 38.135 / (sr / 2.0), btype="high", output="sos")
    return np.vstack([shelf, hp])


def _integrated_lufs(x, sr):
    kw = _filt(_k_weight_sos(sr), x)
    if kw.ndim == 1:
        kw = kw[:, None]
    block = int(0.4 * sr)
    hopb = int(0.1 * sr)
    if len(kw) < block:
        return -np.inf
    n_blocks = (len(kw) - block) // hopb + 1
    idx = np.arange(n_blocks)[:, None] * hopb + np.arange(block)[None, :]
    z = (kw[idx] ** 2).mean(axis=1).sum(axis=1)
    l = -0.691 + 10 * np.log10(np.maximum(z, 1e-12))
    keep = l > -70.0
    if not keep.any():
        return -np.inf
    zg = z[keep].mean()
    rel = -0.691 + 10 * np.log10(max(zg, 1e-12)) - 10.0
    keep2 = keep & (l > rel)
    if not keep2.any():
        return -np.inf
    return -0.691 + 10 * np.log10(max(z[keep2].mean(), 1e-12))


def _true_peak_limiter(x, sr, ceiling=0.97):
    os4 = signal.resample_poly(x, 4, 1, axis=0)
    env = maximum_filter1d(np.abs(os4), size=max(3, int(0.005 * 4 * sr)), axis=0, mode="nearest")
    env = env[::4][:len(x)]
    g = np.minimum(1.0, ceiling / np.maximum(env, 1e-9)).astype(np.float32)
    g = minimum_filter1d(g, size=max(3, int(0.002 * sr)), axis=0, mode="nearest")
    a = np.exp(-1.0 / (0.05 * sr))
    rel = signal.lfilter([1 - a], [1.0, -a], g, axis=0).astype(np.float32)
    g = np.minimum(g, rel)
    if x.ndim == 2:
        g = g[:, None] if g.ndim == 1 else g
    return (x * g).astype(np.float32)


def process_studio_voice(audio, sr, opts, progress_cb=None):
    """Цепочка: HPF+нотчи -> Remove Music(side) -> LSA-denoise -> DeEss -> EQ -> LUFS -> TP-limiter."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    orig_sr = int(sr)
    if orig_sr != SR:
        x = signal.resample_poly(x, SR, orig_sr, axis=0).astype(np.float32)
    if progress_cb:
        progress_cb("High-Pass / hum…")

    if opts.get("wind_cut", True):
        cutoff = 100 if opts.get("strong_denoise") else 75
        x = _filt(_sos_highpass(cutoff, SR, 2), x)
        hum = 50.0
        sos = np.vstack([_sos_notch(hum * k, SR) for k in (1, 2, 3, 4, 5, 6)])
        x = _filt(sos, x)

    if opts.get("remove_music", False) and x.shape[1] == 2:
        mid = 0.5 * (x[:, 0] + x[:, 1])
        side = 0.5 * (x[:, 0] - x[:, 1]) * 0.45
        x = np.column_stack([mid + side, mid - side]).astype(np.float32)

    if opts.get("denoise", True):
        if progress_cb:
            progress_cb("AI Denoise (MMSE-LSA)…")
        chans = []
        for ch in range(x.shape[1]):
            state = {"g": np.ones(N_FFT // 2 + 1, dtype=np.float32),
                     "post": np.ones(N_FFT // 2 + 1, dtype=np.float32)}
            chans.append(_denoise_channel(x[:, ch], opts, state))
        x = np.column_stack(chans) if len(chans) > 1 else chans[0][:, None]

    if opts.get("studio_eq", True):
        if progress_cb:
            progress_cb("Studio EQ…")
        eq = np.vstack([
            _biquad_shelf(120, 1.0, SR, "low"),
            _biquad_peaking(250, -1.5, 1.0, SR),
            _biquad_peaking(3200, 2.5, 1.2, SR),
            _biquad_shelf(10000, 2.0, SR, "high"),
        ])
        x = _filt(eq, x)

    if opts.get("leveler", True):
        if progress_cb:
            progress_cb("Loudness -16 LUFS…")
        loud = _integrated_lufs(x, SR)
        if np.isfinite(loud):
            gain = 10 ** ((-16.0 - loud) / 20.0)
            x = (x * gain).astype(np.float32)

    if progress_cb:
        progress_cb("True-peak limiter…")
    x = _true_peak_limiter(x, SR, 0.97)

    if orig_sr != SR:
        x = signal.resample_poly(x, orig_sr, SR, axis=0).astype(np.float32)
    return np.clip(x, -1.0, 1.0).astype(np.float32)
