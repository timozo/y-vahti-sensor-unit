"""Steadiness test v2: smoothing, hold times and a 'the warm spot is travelling' gate. Settings are chosen on the TRAINING room,
then applied once to the unseen room. Usage: live_eval2.py <full.npz> <prefix> <train_scene>"""
import sys, numpy as np, itertools
Z = np.load(sys.argv[1]); LB, RC, SC = Z['LB'], Z['RC'], Z['SC']; pre = sys.argv[2]; A = int(sys.argv[3]); P = np.load(pre + '_Pall.npy'); TR = np.load('travel.npy'); FPS = 8
def runs(mask, rc):
    c = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]) != 0); out = []
    for a, b in zip(c[::2], c[1::2]):
        cut = np.flatnonzero(np.diff(rc[a:b]) != 0) + 1; e = np.r_[0, cut, b - a]; out += [(a + e[i], a + e[i+1]) for i in range(len(e) - 1)]
    return out
def steady(p, rc, tr, W, H, Hout, G):
    rep = np.full(len(p), -1); w = max(1, int(W * FPS)); st = np.flatnonzero(np.r_[1, np.diff(rc) != 0, 1])
    for a, b in zip(st[:-1], st[1:]):
        x = p[a:b]; n_ = b - a; cs = np.cumsum(np.r_[np.zeros((1, 3)), x], 0); i = np.arange(n_); lo = np.maximum(i + 1 - w, 0)
        c = ((cs[i + 1] - cs[lo]) / (i + 1 - lo)[:, None]).argmax(1)
        c = np.where((tr[a:b] > G) & (c == 2), 0, c)          # a warm spot that travels across the floor is not a person lying
        cur = -1; cand = -1; n = 0; o = np.empty(n_, int); hin = H * FPS; hout = Hout * FPS
        for t in range(n_):
            ct = c[t]
            if ct == cur: cand = -1; n = 0
            else:
                if ct == cand: n += 1
                else: cand = ct; n = 1
                if cur == -1 and n >= FPS or cur == 2 and n >= hout or cur in (0, 1) and n >= (hin if ct == 2 else FPS): cur = cand; cand = -1; n = 0
            o[t] = cur
        rep[a:b] = o
    return rep
def measure(rep, sel, minlen=30):
    i = np.flatnonzero(sel); lb, rc, rep = LB[i], RC[i], rep[i]
    L = [(a, b) for a, b in runs(np.isin(lb, [4, 5]), rc) if (b - a) / FPS >= minlen]
    lat, share, clean, reset, flips, never = [], [], 0, 0, 0, 0
    for a, b in L:
        seg = rep[a:b]; f = np.flatnonzero(seg == 2)
        if len(f) == 0: never += 1; continue
        lat.append(f[0] / FPS); rest = seg[f[0]:]; share.append((rest == 2).mean()); clean += int((rest == 2).all()); reset += int((rest == 0).any()); flips += int((np.diff((rest == 2).astype(int)) == -1).sum())
    SK = 5 * FPS   # skip the first 5 s of each sitting or walking run: the report may still lag behind a real lying period just before
    sit = [(a + SK, b) for a, b in runs(lb == 3, rc) if (b - a) / FPS >= 15]; walk = [(a + SK, b) for a, b in runs(lb == 1, rc) if b - a > SK]
    wl = np.concatenate([rep[a:b] == 2 for a, b in walk]); epi = sum(len([1 for x, y in runs(rep[a:b] == 2, np.zeros(b - a)) if (y - x) / FPS >= 10]) for a, b in walk)
    return dict(periods=len(L), minutes=round(sum(b - a for a, b in L) / FPS / 60, 1), never=never, lat_med=round(float(np.median(lat)), 1) if lat else None, lat_p90=round(float(np.percentile(lat, 90)), 1) if lat else None,
                time_lying=round(float(np.mean(share)), 3) if share else None, worst=round(float(np.min(share)), 2) if share else None, steady_all_through=clean, reset_to_upright=reset, false_responses=flips,
                sit_periods=len(sit), sit_with_lying=round(float(np.mean([(rep[a:b] == 2).any() for a, b in sit])), 3), sit_time_lying=round(float(np.concatenate([rep[a:b] == 2 for a, b in sit]).mean()), 3), sit_minutes=round(sum(b - a for a, b in sit) / FPS / 60, 1), sit_lying_10s_episodes=sum(len([1 for x, y in runs(rep[a:b] == 2, np.zeros(b - a)) if (y - x) / FPS >= 10]) for a, b in sit),
                walk_time_lying=round(float(wl.mean()), 3), walk_minutes=round(len(wl) / FPS / 60, 1), walk_lying_10s_episodes=epi)
def score(rep, sel):
    i = np.flatnonzero(sel); lb, rc, r = LB[i], RC[i], rep[i]
    ly = np.concatenate([r[a:b] == 2 for a, b in runs(np.isin(lb, [4, 5]), rc) if (b - a) / FPS >= 15]).mean()
    return ly - (r[lb == 3] == 2).mean() - (r[lb == 1] == 2).mean()
pa = P.mean(0); train = SC == A; test = SC != A
grid = list(itertools.product((2, 3, 5), (2, 5, 10), (3, 5, 10), (1e9, 2, 3, 4, 6)))
sc = sorted([(round(float(score(steady(pa, RC, TR, *g), train)), 4),) + g for g in grid], reverse=True)
print('best settings on the training room:', sc[:6]); best = sc[0][1:]
print('CHOSEN (W, H_in, H_out, travel gate):', best)
print('UNSEEN >=30s  ', measure(steady(pa, RC, TR, *best), test, 30))
np.save(pre + '_rep2.npy', steady(pa, RC, TR, *best))
mn = 15 if A == 2 else 30
print('UNSEEN >=60s  ', measure(steady(pa, RC, TR, *best), test, 60))
print('UNSEEN >=15s  ', measure(steady(pa, RC, TR, *best), test, 15))
print('same, no gate ', measure(steady(pa, RC, TR, best[0], best[1], best[2], 1e9), test, 30))
print('no smoothing  ', measure(steady(pa, RC, TR, 0.125, 0.125, 0.125, 1e9), test, 30))
for k in range(3): print(f'single net {k}  ', measure(steady(P[k], RC, TR, *best), test, 30))
for g in [(3, 5, 5, 2), (3, 5, 3, 2), (2, 2, 3, 3)]: print('sensitivity', g, measure(steady(pa, RC, TR, *g), test, 30))
