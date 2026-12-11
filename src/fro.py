"""Discrete fading-reference fractional operator (FRO) and baselines.
psi(t)=t on a unit-step grid (time measured in samples)."""
import numpy as np
from scipy.signal import fftconvolve

def gl_weights(gamma, n):
    b = np.empty(n + 1); b[0] = 1.0
    for k in range(1, n + 1):
        b[k] = b[k - 1] * (k - 1 + gamma) / k
    return b

def anchor_coef(gamma, n, lam):
    """g_lambda for window of n steps: sum_k b_k exp(-lam (n-k)); lam=np.inf -> 0."""
    b = gl_weights(gamma, n)
    if np.isinf(lam):
        return float(b[n])          # discrete limit lam->inf removes the anchor sample's own weight
    return float(np.sum(b * np.exp(-lam * (n - np.arange(n + 1)))))

def _conv_valid(q, b):
    # y[t] = sum_{k=0}^{n} b_k q[t-k], defined for t>=n; returns full-length array with nan for t<n
    n = len(b) - 1
    y = np.full(len(q), np.nan)
    c = np.convolve(q, b, mode='full')[:len(q)] if len(b) < 400 else fftconvolve(q, b)[:len(q)]
    y[n:] = c[n:]
    return y

def fro_sliding(q, gamma, n, lam):
    """S(t) = (C^{gamma,lam}_{(t-n)+} q)(t): anchor slides with t at lag n."""
    b = gl_weights(gamma, n)
    y = _conv_valid(q, b)
    g = anchor_coef(gamma, n, lam)
    y[n:] -= g * q[:len(q) - n]
    return y

def fro_sliding_gseq(q, gamma, n, gseq):
    """sliding operator with time-varying anchor coefficient g_t (plug-in lambda)."""
    b = gl_weights(gamma, n)
    y = _conv_valid(q, b)
    y[n:] -= gseq[n:] * q[:len(q) - n]
    return y

def fro_block(q, gamma, L, lam, offset=0):
    """Original block-restart realisation: anchors at offset + mL."""
    N = len(q); y = np.full(N, np.nan)
    b = gl_weights(gamma, L)
    # anchor coefficient at local index j: sum_{k=0}^{j} b_k e^{-lam (j-k)} = (b * e)_j
    e = np.exp(-lam * np.arange(L + 1)) if not np.isinf(lam) else (np.arange(L + 1) == 0).astype(float)
    coef = np.convolve(b, e)[:L + 1]
    starts = list(range(offset, N, L))
    if offset > 0:
        starts = [0] + starts
    for i, s in enumerate(starts):
        e_ = starts[i + 1] if i + 1 < len(starts) else N
        seg = q[s:e_]
        m = len(seg)
        conv = np.convolve(seg, b[:m])[:m]
        y[s:e_] = conv - coef[:m] * seg[0]
    return y

def block_position(N, L, offset=0):
    pos = np.empty(N, dtype=int)
    starts = list(range(offset, N, L))
    if offset > 0: starts = [0] + starts
    for i, s in enumerate(starts):
        e_ = starts[i + 1] if i + 1 < len(starts) else N
        pos[s:e_] = np.arange(e_ - s)
    return pos

def tempered(q, gamma, n, lam):
    """kernel-tempered fractional integral (Sabzikar et al.) truncated to n lags, on raw state."""
    b = gl_weights(gamma, n) * np.exp(-lam * np.arange(n + 1))
    return _conv_valid(q, b)

def ewma(q, alpha):
    y = np.empty_like(q, dtype=float); y[0] = q[0]
    for t in range(1, len(q)):
        y[t] = alpha * q[t] + (1 - alpha) * y[t - 1]
    return y

def rolling_mean_std(q, n):
    c1 = np.cumsum(np.insert(q, 0, 0.0)); c2 = np.cumsum(np.insert(q * q, 0, 0.0))
    m = np.full(len(q), np.nan); s = np.full(len(q), np.nan)
    idx = np.arange(n, len(q))
    S1 = c1[idx] - c1[idx - n]; S2 = c2[idx] - c2[idx - n]   # window q[t-n..t-1]
    m[idx] = S1 / n; s[idx] = np.sqrt(np.maximum(S2 / n - (S1 / n) ** 2, 1e-12))
    return m, s

def lam_from_ratio(gamma, n, r, grid=None):
    """invert r(lam) = (g_lam - b_n)/(G0 - b_n) (monotone decreasing, 1 at lam=0, 0 at lam=inf)."""
    if grid is None: grid = np.concatenate([[0.0], np.logspace(-6, 2, 400)])
    b = gl_weights(gamma, n); G0 = b.sum(); bn = b[n]
    k = np.arange(n + 1)
    rr = np.array([(np.sum(b * np.exp(-l * (n - k))) - bn) / (G0 - bn) for l in grid])
    r = np.clip(r, rr[-1], 1.0)
    return np.interp(-np.asarray(r), -rr, grid)
