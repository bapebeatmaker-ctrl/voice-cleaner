"""Кристальный пост-этап ПОСЛЕ AI-изоляции: всё кроме голоса — в ноль."""
import numpy as np
from scipy import signal
from scipy.fft import rfft, irfft
from scipy.ndimage import uniform_filter1d, minimum_filter1d, maximum_filter1d, median_filter

SR = 48000; N = 1024; HOP = 256; FPB = (20 * SR) // HOP
WIN = np.hanning(N + 1)[:-1].astype(np.float32)
FREQS = np.fft.rfftfreq(N, 1.0 / SR).astype(np.float32)
BAND = (FREQS >= 300) & (FREQS <= 3400)
_E = 0.5772156649015329


def _e1(x):
    x = np.maximum(np.asarray(x, np.float64), 1e-12)
    out = np.empty_like(x); sm = x <= 1.0; xs = x[sm]
    if xs.size:
        acc = np.zeros_like(xs); f = 1.0; pw = np.ones_like(xs)
        for k in range(1, 26):
            f *= k; pw = pw * (-xs); acc += pw / (k * f)
        out[sm] = -_E - np.log(xs) - acc
    xb = x[~sm]
    if xb.size:
        out[~sm] = np.exp(-xb) / xb * ((xb * xb + 2.334733 * xb + 0.250621) / (xb * xb + 3.330657 * xb + 1.681534))
    return out


def _bq(f0, db, q, sr, kind="peak"):
    A = 10 ** (db / 40); w0 = 2 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0); al = sw / (2 * q); sA = 2 * np.sqrt(A) * al
    if kind == "peak":
        b = [1 + al * A, -2 * cw, 1 - al * A]; a = [1 + al / A, -2 * cw, 1 - al / A]
    elif kind == "high":
        b = [A * ((A + 1) + (A - 1) * cw + sA), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sA)]
        a = [(A + 1) - (A - 1) * cw + sA, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sA]
    else:
        b = [A * ((A + 1) - (A - 1) * cw + sA), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sA)]
        a = [(A + 1) + (A - 1) * cw + sA, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sA]
    return np.array([[b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]])


def _filt(sos, x):
    return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)


def _views(x):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, (N, N)), N)[::HOP]


def _chunks(K):
    for k0 in range(0, K, FPB):
        yield k0, min(K, k0 + FPB)


def _noise_local(m2):
    sm = uniform_filter1d(m2, size=9, axis=0, mode="nearest")
    return minimum_filter1d(sm, size=max(8, int(2.0 * SR / HOP)), axis=0, mode="nearest") * 1.8 + 1e-12


def _metrics(v):
    K = len(v); snr = np.zeros(K, np.float32); en = np.zeros(K, np.float32); hm = np.zeros(K, np.float32)
    for a, b in _chunks(K):
        m2 = (lambda s: (s.real ** 2 + s.imag ** 2).astype(np.float32))(rfft((v[a:b] * WIN).astype(np.float32), axis=1, workers=-1))
        nz = _noise_local(m2)
        snr[a:b] = (m2[:, BAND] / nz[:, BAND]).mean(1); en[a:b] = m2.sum(1)
        bd = m2[:, BAND] + 1e-12
        hm[a:b] = np.clip((0.55 - np.exp(np.mean(np.log(bd), 1)) / np.mean(bd, 1)) / 0.35, 0, 1)
    return snr, en / (np.percentile(en, 20) * 2.5 + 1e-12), en, hm


def _gate(snr, enr, hm, strong):
    p = np.clip(0.35 * np.clip(np.log10(np.maximum(snr, 1e-3)) / 1.2, 0, 1)
                + 0.35 * np.clip(np.log10(np.maximum(enr, 1e-3)) / 1.0, 0, 1) + 0.30 * hm, 0, 1)
    thr = 0.40 if strong else 0.32
    binm = (p > thr).astype(np.float32)
    hang = maximum_filter1d(binm, size=max(3, int((0.10 if strong else 0.12) * SR / HOP)), mode="nearest")
    return hang, p < thr * 0.5


def _time_gate(hang, n):
    g = np.interp(np.arange(n, dtype=np.float32),
                  (np.arange(len(hang)) * HOP - N / 2).astype(np.float32), hang).astype(np.float32)
    return np.clip(uniform_filter1d(g, size=max(3, int(0.006 * SR)), mode="nearest"), 0, 1)


def _print(v, quiet, en):
    nb = N // 2 + 1; K = len(v)

    def acc(mask):
        s = np.zeros(nb, np.float64); c = 0
        for a, b in _chunks(K):
            sel = mask[a:b]
            if not sel.any():
                continue
            m2 = (lambda sp: (sp.real ** 2 + sp.imag ** 2).astype(np.float32))(
                rfft((v[a:b] * WIN).astype(np.float32)[sel], axis=1, workers=-1))
            s += m2.sum(0, dtype=np.float64); c += int(sel.sum())
        return s, c

    s, c = acc(quiet)
    if c < int(0.25 * SR / HOP):
        s, c = acc(en <= np.percentile(en, 12))
    if c == 0:
        s, c = acc(np.ones(K, bool))
    pr = (s / max(c, 1)).astype(np.float32) + 1e-12
    med = median_filter(pr, size=31, mode="nearest")
    pk = (pr > 6 * med) & (pr > np.percentile(pr, 90) * 0.3) & (FREQS >= 400)
    tg = np.ones(nb, np.float32); idx = np.where(pk)[0]; groups = []
    for i in idx:
        if groups and i - groups[-1][-1] <= 2:
            groups[-1].append(i)
        else:
            groups.append([i])
    for g in groups:
        f0 = float(FREQS[g[len(g) // 2]]); w = max(30.0, f0 * 0.03)
        tg = np.minimum(tg, (0.06 + 0.94 * np.clip((np.abs(FREQS - f0) / w) ** 2, 0, 1)).astype(np.float32))
    return pr, tg


def _lsa(m2, nz, st, floor):
    post = m2 / nz
    xi = np.maximum(0.92 * (st["g"] ** 2) * st["post"] + 0.08 * np.maximum(post - 1, 0), 1e-6)
    g = np.clip((xi / (1 + xi)) * np.exp(0.5 * _e1(np.clip(xi / (1 + xi) * post, 1e-6, 60))), floor, 1).astype(np.float32)
    g = uniform_filter1d(g, size=5, axis=1, mode="nearest")
    g = signal.lfilter([0.35], [1.0, -0.65], g, axis=0).astype(np.float32)
    st["g"] = g[-1].copy(); st["post"] = post[-1].copy()
    return g


def _pass2(v, hang, pr, tg, opts, st):
    n = len(v) * HOP - N
    acc = np.zeros(n + N, np.float32); norm = np.zeros(n + N, np.float32)
    strong = bool(opts.get("strong_denoise")); floor = 0.015 if strong else 0.03
    w2 = WIN ** 2
    for a, b in _chunks(len(v)):
        sp = rfft((v[a:b] * WIN).astype(np.float32), axis=1, workers=-1)
        m2 = (sp.real ** 2 + sp.imag ** 2).astype(np.float32)
        nz = 0.5 * pr[None, :] + 0.5 * _noise_local(m2)
        vad = hang[a:b]
        g = _lsa(m2, nz, st, floor)
        post = m2 / nz
        g = g * (0.45 + 0.55 * np.clip(post / (post + 1.5), 0, 1))
        g = np.maximum(g, floor) * tg[None, :] * vad[:, None]
        q = vad < 0.05
        if q.any():
            pr = (0.95 * pr + 0.05 * m2[q].mean(0)).astype(np.float32)
        rec = irfft(sp * g, n=N, axis=1, workers=-1).astype(np.float32) * WIN
        for i in range(rec.shape[0]):
            p = (a + i) * HOP - N
            if 0 <= p and p + N <= acc.shape[0]:
                acc[p:p + N] += rec[i]; norm[p:p + N] += w2
    return (acc[:n] / np.maximum(norm[:n], 1e-6)).astype(np.float32)


def _expander(x, sr):
    env = np.sqrt(uniform_filter1d(x * x, size=max(3, int(0.010 * sr)), axis=0, mode="nearest") + 1e-12)
    g = np.clip((env / (np.percentile(env, 20) + 1e-9) - 1.5) / 1.2, 0, 1)
    g = maximum_filter1d(g, size=max(3, int(0.08 * sr)), axis=0, mode="nearest")
    g = uniform_filter1d(g, size=max(3, int(0.004 * sr)), axis=0, mode="nearest")
    return (x * (g[:, None] if x.ndim == 2 else g)).astype(np.float32)


def _lufs(x, sr):
    kw = _filt(np.vstack([_bq(1681.974, 3.999, 0.707, sr, "high"),
                          signal.butter(2, 38.135 / (sr / 2), btype="high", output="sos")]), x)
    if kw.ndim == 1:
        kw = kw[:, None]
    blk, hopb = int(0.4 * sr), int(0.1 * sr)
    if len(kw) < blk:
        return -np.inf
    nb = (len(kw) - blk) // hopb + 1
    idx = np.arange(nb)[:, None] * hopb + np.arange(blk)[None, :]
    z = (kw[idx] ** 2).mean(1).sum(1)
    l = -0.691 + 10 * np.log10(np.maximum(z, 1e-12))
    keep = l > -70
    if not keep.any():
        return -np.inf
    rel = -0.691 + 10 * np.log10(max(z[keep].mean(), 1e-12)) - 10
    k2 = keep & (l > rel)
    return -0.691 + 10 * np.log10(max(z[k2].mean(), 1e-12)) if k2.any() else -np.inf


def _comp(x, sr):
    env = maximum_filter1d(np.abs(x), size=max(3, int(0.003 * sr)), axis=0, mode="nearest")
    a = np.exp(-1 / (0.08 * sr))
    env = signal.lfilter([1 - a], [1.0, -a], env, axis=0)
    over = 20 * np.log10(np.maximum(env, 1e-9)) + 10.0
    gr = np.where(over <= -3, 0, np.where(over >= 3, over * 0.6, ((over + 3) ** 2) / 12 * 0.6))
    gr = signal.lfilter([0.2], [1.0, -0.8], gr, axis=0)
    g = (10 ** (-gr / 20)).astype(np.float32)
    return (x * (g[:, None] if x.ndim == 2 and g.ndim == 1 else g)).astype(np.float32)


def _limit(x, sr):
    os4 = signal.resample_poly(x, 4, 1, axis=0)
    env = maximum_filter1d(np.abs(os4), size=max(3, int(0.004 * 4 * sr)), axis=0, mode="nearest")[::4][:len(x)]
    g = np.minimum(1.0, 0.98 / np.maximum(env, 1e-9)).astype(np.float32)
    g = minimum_filter1d(g, size=max(3, int(0.0015 * sr)), axis=0, mode="nearest")
    a = np.exp(-1 / (0.04 * sr))
    g = np.minimum(g, signal.lfilter([1 - a], [1.0, -a], g, axis=0).astype(np.float32))
    return (x * (g[:, None] if x.ndim == 2 and g.ndim == 1 else g)).astype(np.float32)


def crystal_post(audio, sr, opts=None, progress_cb=None):
    opts = opts or {}
    x = np.asarray(audio, np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if int(sr) != SR:
        x = signal.resample_poly(x, SR, int(sr), axis=0).astype(np.float32)
    if progress_cb:
        progress_cb("Кристалл: VAD + ноль между фразами…")
    x = _filt(signal.butter(2, 75 / (SR / 2), btype="high", output="sos"), x)
    x = _filt(np.vstack([signal.tf2sos(*signal.iirnotch(50.0 * k, 35.0, fs=SR)) for k in (1, 2, 3, 4, 5, 6)]), x)
    chans = []
    for ch in range(x.shape[1]):
        v = _views(x[:, ch])
        snr, enr, en, hm = _metrics(v)
        hang, quiet = _gate(snr, enr, hm, bool(opts.get("strong_denoise")))
        pr, tg = _print(v, quiet, en)
        st = {"g": np.ones(N // 2 + 1, np.float32), "post": np.ones(N // 2 + 1, np.float32)}
        cl = _pass2(v, hang, pr, tg, opts, st)
        cl = cl * _time_gate(hang, len(cl))
        chans.append(_expander(cl, SR))
    x = np.column_stack(chans)
    if opts.get("studio_eq", True):
        x = _filt(np.vstack([_bq(120, 1.0, 0.707, SR, "low"), _bq(250, -1.0, 1.0, SR),
                             _bq(3200, 2.0, 1.2, SR), _bq(10000, 1.5, 0.707, SR, "high")]), x)
    if opts.get("leveler", True):
        if progress_cb:
            progress_cb("Кристалл: громкость -16 LUFS…")
        loud = _lufs(x, SR)
        if np.isfinite(loud):
            x = (x * 10 ** ((-16 - loud) / 20)).astype(np.float32)
        x = _comp(x, SR)
        l2 = _lufs(x, SR)
        trim = 10 ** ((-16 - l2) / 20) if np.isfinite(l2) else 1.0
        x = (x * min(trim, 0.98 / (float(np.max(np.abs(x))) + 1e-9))).astype(np.float32)
    x = _limit(x, SR)
    if int(sr) != SR:
        x = signal.resample_poly(x, int(sr), SR, axis=0).astype(np.float32)
    return np.clip(x, -1, 1).astype(np.float32)


def clean_audio(audio, sr, opts=None, progress_cb=None):
    """Совместимость: пост-этап уже применён движком, здесь не дублируем."""
    return np.asarray(audio, np.float32)


def post_process(voice, sr=48000):
    return np.asarray(voice, np.float32)
