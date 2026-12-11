"""Sensor-aligned health indicators from one charge (torch, differentiable in V/I/T).

Windows (end of charge, protocol-invariant):
  voltage window: CC phase with V in [V_END-0.2, CV start)
  current window: CV phase with I in [0.1, 0.5] A
Window masks are not differentiable (selection); statistics are.
"""
import numpy as np
import torch
from ds import DT_MAX, CELLS, HI_CSV

V_END, CV_TOL = 4.2, 0.005
GROUPS = {
    "V": ["v_mean", "v_std", "v_kurt", "v_skew", "v_slope", "v_entropy"],
    "I": ["i_mean", "i_std", "i_kurt", "i_skew", "i_slope", "i_entropy", "cc_q", "cv_q"],
    "T": ["t_std", "t_rise"],  # relative only: absolute T tracks seasonal ambient (Sep->Feb)
    "clock": ["cc_time", "cv_time"],  # + cycle index appended by the dataset
}
NAMES = [n for g in GROUPS.values() for n in g]


def _stats(x, t):
    m, s = x.mean(), x.std()
    z = (x - m) / (s + 1e-9)
    tc = t - t.mean()
    slope = (tc * (x - m)).sum() / (tc.pow(2).sum() + 1e-9)
    p = x.abs() / x.abs().sum()
    ent = -(p * torch.log(p + 1e-12)).sum()
    return [m, s, z.pow(4).mean() - 3.0, z.pow(3).mean(), slope, ent]


def _q(I, t):
    return (0.5 * (I[1:] + I[:-1]) * (t[1:] - t[:-1]).clamp(0, DT_MAX)).sum() / 3600.0


def charge_slice(z, a, b):
    """Rows [s, e) of cycle rows [a, b) that the HIs see: cycle start to last I > 0 (None if no charge)."""
    pos = np.flatnonzero(z["I"][a:b] > 0)
    return (a, a + int(pos[-1]) + 1) if len(pos) else None


def charge_features(t, V, I, T):
    """t,V,I,T: 1-D tensors of one cycle up to end of charge. Returns tensor[len(NAMES)] or None."""
    chg = I > 0.05
    cv = chg & (V >= V_END - CV_TOL)
    if cv.sum() < 5:
        return None
    cv_start = int(torch.nonzero(cv)[0])
    idx = torch.arange(len(V))
    vw = chg & (idx < cv_start) & (V >= V_END - 0.2)
    iw = cv & (idx >= cv_start) & (I >= 0.1) & (I <= 0.5)
    if vw.sum() < 5 or iw.sum() < 5:
        return None
    f = _stats(V[vw], t[vw]) + _stats(I[iw], t[iw]) + [_q(I[vw], t[vw]), _q(I[iw], t[iw])]
    Tc = T[chg]
    f += [Tc.std(), Tc.max() - Tc[0]]
    f += [t[vw][-1] - t[vw][0], t[iw][-1] - t[iw][0]]
    return torch.stack(f)


def charge_features_batch(t, V, I, T, seg, n):
    """charge_features for n cycles at once (GPU friendly). t, V, I, T: the slices of all cycles end to end;
    seg: cycle number 0..n-1 of each element, ascending. Returns F [n, len(NAMES)] and ok [n] (False = None)."""
    dev, N = V.device, len(V)
    pos = torch.arange(N, device=dev)
    cnt = lambda k: torch.bincount(seg[k], minlength=n)
    ext = lambda k, fill, how: torch.full((n,), fill, device=dev).scatter_reduce_(0, seg[k], pos[k], how)
    chg = I > 0.05
    cv = chg & (V >= V_END - CV_TOL)
    cvs = ext(cv, N, "amin")[seg]
    vw = chg & (pos < cvs) & (V >= V_END - 0.2)
    iw = cv & (pos >= cvs) & (I >= 0.1) & (I <= 0.5)
    ok = (cnt(cv) >= 5) & (cnt(vw) >= 5) & (cnt(iw) >= 5)

    def S(v, s):
        return torch.zeros(n, dtype=v.dtype, device=dev).index_add_(0, s, v)

    def stats(k, x):
        x, tt, s = x[k], t[k], seg[k]
        c = cnt(k).to(x.dtype)
        m = S(x, s) / c
        xc = x - m[s]
        sd = (S(xc ** 2, s) / (c - 1)).sqrt()
        z = xc / (sd[s] + 1e-9)
        tc = tt - (S(tt, s) / c)[s]
        p = x.abs() / S(x.abs(), s)[s]
        return [m, sd, S(z ** 4, s) / c - 3.0, S(z ** 3, s) / c, S(tc * xc, s) / (S(tc ** 2, s) + 1e-9),
                -S(p * torch.log(p + 1e-12), s)]

    def q(k):
        x, tt, s = I[k], t[k], seg[k]
        same = s[1:] == s[:-1]
        v = 0.5 * (x[1:] + x[:-1]) * (tt[1:] - tt[:-1]).clamp(0, DT_MAX)
        return S(v[same], s[:-1][same]) / 3600.0

    span = lambda k: t[ext(k, -1, "amax").clamp(0, N - 1)] - t[ext(k, N, "amin").clamp(0, N - 1)]
    Tc, sc = T[chg], seg[chg]
    c = cnt(chg).to(T.dtype)
    t_sd = (S((Tc - (S(Tc, sc) / c)[sc]) ** 2, sc) / (c - 1)).sqrt()
    t_max = torch.full((n,), -torch.inf, dtype=T.dtype, device=dev).scatter_reduce_(0, sc, Tc, "amax")
    t_rise = t_max - T[ext(chg, N, "amin").clamp(0, N - 1)]
    f = stats(vw, V) + stats(iw, I) + [q(vw), q(iw), t_sd, t_rise, span(vw), span(iw)]
    return torch.stack(f, 1), ok


def cell_features(d: dict):
    """d: loaded npz of one cell. Returns (cycle_ids, features[n, F], soh[n])."""
    t, V, I, T, cyc = (torch.from_numpy(d[k]).double() for k in ("t", "V", "I", "T", "cycle"))
    cyc = cyc.long()
    starts = torch.nonzero(torch.diff(cyc, prepend=cyc[:1] - 1)).squeeze(1).tolist() + [len(cyc)]
    ids, feats = [], []
    for a, b in zip(starts[:-1], starts[1:]):
        w = charge_slice(d, a, b)
        if w is None:
            continue
        s, e = w
        f = charge_features(t[s:e], V[s:e], I[s:e], T[s:e])
        if f is not None:
            ids.append(int(cyc[a]))
            feats.append(f)
    ids = np.array(ids)
    return ids, torch.stack(feats).numpy(), d["soh"][ids]


def cell_table(f):
    import pandas as pd
    torch.set_num_threads(1)
    d = dict(np.load(f))
    ids, X, soh = cell_features(d)
    df = pd.DataFrame(X, columns=NAMES)
    df.insert(0, "cycle", ids)
    df.insert(0, "batch", int(d["batch"]))
    df.insert(0, "cell", f.stem)
    df["anchor"] = d["anchor"][ids]
    df["soh"] = soh
    print(f"{f.stem:24s} {len(ids)}/{len(d['soh'])} cycles", flush=True)
    return df


def main():
    """Build sensor-aligned HI table for all cells of DS -> data/proc/<DS>_hi.csv"""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(cell_table, sorted(CELLS.glob("*.npz"))))
    pd.concat(rows).to_csv(HI_CSV, index=False)


if __name__ == "__main__":
    main()
