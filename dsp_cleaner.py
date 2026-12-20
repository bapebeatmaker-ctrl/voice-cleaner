"""VOICE CLEANER DSP: слепок шума + кристальная очистка БЕЗ задавливания голоса.
Скан всей дорожки -> маска речи -> слепок шума -> вычитание с защитой голоса ->
VAD-тишина -> остаточный экспандер -> EQ -> мягкий компрессор + LUFS -16 ->
true-peak limiter 0.98 (голос остаётся громким и живым).
"""
import os
import threading
import numpy as np
from scipy import signal

try:
    import torch
    from df.enhance import enhance as _df_enhance, init_df as _df_init
    HAS_DEEPFILTER = True
except Exception:
    torch = None
    _df_enhance = None
    _df_init = None
    HAS_DEEPFILTER = False
from scipy.fft import rfft, irfft
from scipy.ndimage import uniform_filter1d, minimum_filter1d, maximum_filter1d, median_filter

HAS_RNN = False
HAS_NOISEREDUCE = False

_DF_MODEL = None
_DF_STATE = None
_DF_LOCK = threading.Lock()

SR = 48000
N_FFT = 1024
HOP = 256
BLOCK = 20 * SR
FPB = BLOCK // HOP
_WIN = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR).astype(np.float32)
_BAND = (_FREQS >= 300) & (_FREQS <= 3400)
_EULER = 0.5772156649015329



def _get_deepfilter():
    """Load the pretrained DeepFilterNet model once, on CPU, when processing starts."""
    global _DF_MODEL, _DF_STATE
    if not HAS_DEEPFILTER:
        raise RuntimeError("DeepFilterNet не установлен")
    if _DF_MODEL is None:
        with _DF_LOCK:
            if _DF_MODEL is None:
                if torch.get_num_threads() > 4:
                    torch.set_num_threads(4)
                model, state, _ = _df_init()
                model = model.to(device="cpu").eval()
                _DF_MODEL, _DF_STATE = model, state
    return _DF_MODEL, _DF_STATE


def _deepfilter_channel(audio):
    """Run the pretrained neural speech denoiser on one 48 kHz channel."""
    model, state = _get_deepfilter()
    tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
    with torch.inference_mode():
        cleaned = _df_enhance(model, state, tensor)
    if hasattr(cleaned, "detach"):
        cleaned = cleaned.detach().cpu().numpy()
    cleaned = np.asarray(cleaned, dtype=np.float32).reshape(-1)
    if len(cleaned) < len(audio):
        cleaned = np.pad(cleaned, (0, len(audio) - len(cleaned)))
    elif len(cleaned) > len(audio):
        cleaned = cleaned[:len(audio)]
    if not np.isfinite(cleaned).all():
        raise RuntimeError("DeepFilterNet вернул некорректный аудиосигнал")
    return cleaned


def _deepfilter_stereo(audio, progress_cb=None):
    """Denoise channels independently to avoid stereo phase cancellation."""
    channels = []
    for index in range(audio.shape[1]):
        if progress_cb:
            progress_cb(f"DeepFilterNet AI: очистка канала {index + 1}/{audio.shape[1]}…")
        channels.append(_deepfilter_channel(audio[:, index]))
    return np.column_stack(channels).astype(np.float32)



def _e1(x):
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
    b0, b1, b2 = 1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A
    a0, a1, a2 = 1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A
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


def _frame_views(x):
    xp = np.pad(x, (N_FFT, N_FFT))
    return np.lib.stride_tricks.sliding_window_view(xp, N_FFT)[::HOP]


def _chunks(K):
    for k0 in range(0, K, FPB):
        yield k0, min(K, k0 + FPB)


def _noise_psd_local(mag2):
    smooth = uniform_filter1d(mag2, size=9, axis=0, mode="nearest")
    win_frames = max(8, int(2.0 * SR / HOP))
    floor = minimum_filter1d(smooth, size=win_frames, axis=0, mode="nearest")
    return floor * 1.8 + 1e-12


def _pass1_metrics(views):
    K = len(views)
    snr = np.zeros(K, dtype=np.float32)
    energy = np.zeros(K, dtype=np.float32)
    for k0, k1 in _chunks(K):
        frames = (views[k0:k1] * _WIN).astype(np.float32)
        spec = rfft(frames, axis=1, workers=-1)
        mag2 = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        noise = _noise_psd_local(mag2)
        snr[k0:k1] = (mag2[:, _BAND] / noise[:, _BAND]).mean(axis=1)
        energy[k0:k1] = mag2.sum(axis=1)
    noise_ref = np.percentile(energy, 20) * 2.5 + 1e-12
    enr = energy / noise_ref
    return snr, enr, energy


def _make_gate(snr, enr, strong):
    m_snr = np.clip(np.log10(np.maximum(snr, 1e-3)) / 1.2, 0.0, 1.0)
    m_en = np.clip(np.log10(np.maximum(enr, 1e-3)) / 1.0, 0.0, 1.0)
    p = np.clip(0.4 * m_snr + 0.6 * m_en, 0.0, 1.0)
    thr = 0.32 if strong else 0.26
    binary = (p > thr).astype(np.float32)
    hang_s = 0.14 if strong else 0.20
    hang = maximum_filter1d(binary, size=max(3, int(hang_s * SR / HOP)), mode="nearest")
    gate = uniform_filter1d(hang, size=5, mode="nearest").astype(np.float32)
    quiet = (p < thr * 0.5)
    return gate, quiet


def _learn_noise_print(views, quiet, energy):
    nb = N_FFT // 2 + 1
    K = len(views)

    def accumulate(mask):
        sums = np.zeros(nb, dtype=np.float64)
        cnt = 0
        for k0, k1 in _chunks(K):
            sel = mask[k0:k1]
            if not sel.any():
                continue
            frames = (views[k0:k1] * _WIN).astype(np.float32)
            spec = rfft(frames[sel], axis=1, workers=-1)
            mag2 = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
            sums += mag2.sum(axis=0, dtype=np.float64)
            cnt += int(sel.sum())
        return sums, cnt

    sums, cnt = accumulate(quiet)
    if cnt < int(0.25 * SR / HOP):
        thr_e = np.percentile(energy, 12)
        sums, cnt = accumulate(energy <= thr_e)
    if cnt == 0:
        sums, cnt = accumulate(np.ones(K, dtype=bool))
    print_psd = (sums / max(cnt, 1)).astype(np.float32) + 1e-12

    med = median_filter(print_psd, size=31, mode="nearest")
    peaks = (print_psd > 6.0 * med) & (print_psd > np.percentile(print_psd, 90) * 0.3) & (_FREQS >= 400)
    tonal_gain = np.ones(nb, dtype=np.float32)
    idx = np.where(peaks)[0]
    groups = []
    for i in idx:
        if groups and i - groups[-1][-1] <= 2:
            groups[-1].append(i)
        else:
            groups.append([i])
    for g in groups:
        f0 = float(_FREQS[g[len(g) // 2]])
        width = max(30.0, f0 * 0.03)
        d = np.abs(_FREQS - f0)
        tonal_gain = np.minimum(tonal_gain, (0.06 + 0.94 * np.clip((d / width) ** 2, 0.0, 1.0)).astype(np.float32))
    return print_psd, tonal_gain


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
    thr = np.percentile(env, 85) * 1.15 + 1e-9
    red_db = -np.minimum(6.0, 5.0 * np.maximum(0.0, env / thr - 1.0))
    red_db = signal.lfilter([0.25], [1.0, -0.75], red_db, axis=0)
    g = (10 ** (red_db / 20.0)).astype(np.float32)
    mask = np.zeros_like(freqs)
    mask[band] = 1.0
    edge = (freqs >= 4200) & (freqs < 5000)
    mask[edge] = 0.5 * (1 - np.cos(np.pi * (freqs[edge] - 4200) / 800))
    edge2 = (freqs > 9000) & (freqs <= 10200)
    mask[edge2] = 0.5 * (1 + np.cos(np.pi * (freqs[edge2] - 9000) / 1200))
    return g, mask.astype(np.float32)


def _pass2_clean(views, gate, print_psd, tonal_gain, opts, state):
    n = len(views) * HOP - N_FFT
    acc = np.zeros(n + N_FFT, dtype=np.float32)
    norm = np.zeros(n + N_FFT, dtype=np.float32)
    freqs = _FREQS
    strong = bool(opts.get("strong_denoise"))
    floor_speech = 0.10 if strong else 0.14
    floor_noise = 0.02 if strong else 0.04
    beta = 1.45 if strong else 1.15
    do_music = bool(opts.get("remove_music"))
    do_deess = bool(opts.get("deesser"))
    win2 = _WIN ** 2
    nm = np.sqrt(print_psd)[None, :]
    for k0, k1 in _chunks(len(views)):
        frames = (views[k0:k1] * _WIN).astype(np.float32)
        spec = rfft(frames, axis=1, workers=-1)
        mag2 = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        local = _noise_psd_local(mag2)
        noise = 0.5 * print_psd[None, :] + 0.5 * local
        vad = gate[k0:k1]
        floor_map = floor_noise + (floor_speech - floor_noise) * vad[:, None]
        g_lsa = _lsa_gain(mag2, noise, state, floor_speech)
        g_lsa = np.maximum(g_lsa, floor_map)
        mag = np.sqrt(mag2)
        beta_map = beta * (1.0 - 0.65 * vad[:, None])
        g_ss = np.clip(1.0 - beta_map * nm / (mag + 1e-9), 0.0, 1.0)
        g_ss = np.maximum(g_ss, floor_map)
        g = g_lsa * (0.35 + 0.65 * g_ss)
        g = np.maximum(g, floor_map * vad[:, None])
        g = g * tonal_gain[None, :]
        g = g * vad[:, None]
        if do_music:
            g = g * _music_gain(mag2, vad, freqs)
        if do_deess:
            gd, mask = _deess_gain(mag2, freqs)
            if gd is not None:
                g = g * (1.0 - mask[None, :] * (1.0 - gd[:, None]))
        q = vad < 0.05
        if q.any():
            print_psd = (0.95 * print_psd + 0.05 * mag2[q].mean(axis=0)).astype(np.float32)
            nm = np.sqrt(print_psd)[None, :]
        spec = spec * g
        rec = irfft(spec, n=N_FFT, axis=1, workers=-1).astype(np.float32) * _WIN
        for i in range(rec.shape[0]):
            p = (k0 + i) * HOP - N_FFT
            if p < 0 or p + N_FFT > acc.shape[0]:
                continue
            acc[p:p + N_FFT] += rec[i]
            norm[p:p + N_FFT] += win2
    out = acc[:n] / np.maximum(norm[:n], 1e-6)
    return out.astype(np.float32)


def _residual_expander(x, sr):
    """Дочищает остаточный шум между словами, не трогая речь."""
    win = max(3, int(0.010 * sr))
    env = np.sqrt(uniform_filter1d(x * x, size=win, axis=0, mode="nearest") + 1e-12)
    noise_rms = np.percentile(env, 20) + 1e-9
    ratio = env / noise_rms
    g = np.clip((ratio - 1.1) / 1.2, 0.0, 1.0)
    g = maximum_filter1d(g, size=max(3, int(0.06 * sr)), axis=0, mode="nearest")
    g = uniform_filter1d(g, size=max(3, int(0.004 * sr)), axis=0, mode="nearest")
    if x.ndim == 2:
        g = g[:, None]
    return (x * g).astype(np.float32)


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


def _soft_compressor(x, sr, thr=-10.0, knee=6.0, ratio=2.5):
    env = maximum_filter1d(np.abs(x), size=max(3, int(0.003 * sr)), axis=0, mode="nearest")
    a = np.exp(-1.0 / (0.08 * sr))
    env = signal.lfilter([1 - a], [1.0, -a], env, axis=0)
    db = 20 * np.log10(np.maximum(env, 1e-9))
    over = db - thr
    lin = over * (1 - 1 / ratio)
    soft = ((over + knee / 2) ** 2) / (2 * knee) * (1 - 1 / ratio)
    gr = np.where(over <= -knee / 2, 0.0, np.where(over >= knee / 2, lin, soft))
    gr = signal.lfilter([0.2], [1.0, -0.8], gr, axis=0)
    g = (10 ** (-gr / 20.0)).astype(np.float32)
    if x.ndim == 2:
        g = g[:, None] if g.ndim == 1 else g
    return (x * g).astype(np.float32)


def _true_peak_limiter(x, sr, ceiling=0.98):
    os4 = signal.resample_poly(x, 4, 1, axis=0)
    env = maximum_filter1d(np.abs(os4), size=max(3, int(0.004 * 4 * sr)), axis=0, mode="nearest")
    env = env[::4][:len(x)]
    g = np.minimum(1.0, ceiling / np.maximum(env, 1e-9)).astype(np.float32)
    g = minimum_filter1d(g, size=max(3, int(0.0015 * sr)), axis=0, mode="nearest")
    a = np.exp(-1.0 / (0.04 * sr))
    rel = signal.lfilter([1 - a], [1.0, -a], g, axis=0).astype(np.float32)
    g = np.minimum(g, rel)
    if x.ndim == 2:
        g = g[:, None] if g.ndim == 1 else g
    return (x * g).astype(np.float32)


def _level_and_limit(x, sr):
    loud = _integrated_lufs(x, sr)
    g = 10 ** ((-16.0 - loud) / 20.0) if np.isfinite(loud) else 1.0
    x = (x * g).astype(np.float32)
    x = _soft_compressor(x, sr)
    loud2 = _integrated_lufs(x, sr)
    trim = 10 ** ((-16.0 - loud2) / 20.0) if np.isfinite(loud2) else 1.0
    peak = float(np.max(np.abs(x))) + 1e-9
    trim = min(trim, 0.98 / peak)
    x = (x * trim).astype(np.float32)
    return _true_peak_limiter(x, sr, 0.98)


def process_studio_voice(audio, sr, opts, progress_cb=None):
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    orig_sr = int(sr)
    if orig_sr != SR:
        x = signal.resample_poly(x, SR, orig_sr, axis=0).astype(np.float32)

    if progress_cb:
        progress_cb("Анализ и удаление гула…")
    if opts.get("wind_cut", True):
        cutoff = 80 if opts.get("strong_denoise") else 55
        x = _filt(_sos_highpass(cutoff, SR, 2), x)
        # Only mains hum: broad harmonic notches were damaging the voice fundamentals.
        x = _filt(_sos_notch(50.0, SR, q=28.0), x)

    if opts.get("denoise", True):
        if HAS_DEEPFILTER:
            try:
                x = _deepfilter_stereo(x, progress_cb)
                if opts.get("strong_denoise", False):
                    if progress_cb:
                        progress_cb("Максимальное подавление остаточного шума…")
                    x = np.column_stack([
                        _residual_expander(x[:, ch], SR) for ch in range(x.shape[1])
                    ]).astype(np.float32)
            except Exception as model_error:
                if progress_cb:
                    progress_cb(f"AI недоступен ({model_error}); включён резервный фильтр…")
                x = _spectral_fallback(x, opts, progress_cb)
        else:
            if progress_cb:
                progress_cb("DeepFilterNet не установлен; резервная очистка…")
            x = _spectral_fallback(x, opts, progress_cb)

    if opts.get("studio_eq", True):
        if progress_cb:
            progress_cb("Естественная коррекция тембра…")
        eq = np.vstack([
            _biquad_shelf(120, 0.6, SR, "low"),
            _biquad_peaking(250, -0.8, 1.0, SR),
            _biquad_peaking(3200, 1.5, 1.2, SR),
            _biquad_shelf(10000, 0.8, SR, "high"),
        ])
        x = _filt(eq, x)

    if opts.get("leveler", True):
        if progress_cb:
            progress_cb("Выравнивание громкости и защита пиков…")
        x = _level_and_limit(x, SR)
    else:
        x = _true_peak_limiter(x, SR, 0.98)

    if orig_sr != SR:
        x = signal.resample_poly(x, orig_sr, SR, axis=0).astype(np.float32)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _spectral_fallback(audio, opts, progress_cb=None):
    """Fallback only: original two-pass spectral denoiser for machines without the AI model."""
    channels = []
    for ch in range(audio.shape[1]):
        if progress_cb:
            progress_cb("Резервная спектральная очистка…")
        views = _frame_views(audio[:, ch])
        snr, enr, energy = _pass1_metrics(views)
        gate, quiet = _make_gate(snr, enr, bool(opts.get("strong_denoise")))
        print_psd, tonal_gain = _learn_noise_print(views, quiet, energy)
        state = {"g": np.ones(N_FFT // 2 + 1, dtype=np.float32),
                 "post": np.ones(N_FFT // 2 + 1, dtype=np.float32)}
        cleaned = _pass2_clean(views, gate, print_psd, tonal_gain, opts, state)
        channels.append(_residual_expander(cleaned, SR))
    return np.column_stack(channels).astype(np.float32)

