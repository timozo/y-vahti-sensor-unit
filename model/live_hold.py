"""What if a person lies still for 10 minutes? Extend each long lying period of the unseen room by replaying its own frames
back and forth, with the live background running from the start of the recording. Usage: live_hold.py <full.npz> <net_prefix> <test_scene> W H Hout"""
import sys, numpy as np, torch
from live import Net, live_diff, predict, T_PERSON
sys.argv_ = sys.argv; Z = np.load(sys.argv[1]); PX, LB, RC, SC = Z['PX'], Z['LB'], Z['RC'], Z['SC']; pre = sys.argv[2]; B = int(sys.argv[3]); W, H, Ho = map(float, sys.argv[4:7])
nets = []
for k in range(3):
    n = Net(); n.load_state_dict(torch.load(f'{pre}_net{k}.pt')); nets.append(n)
FPS = 8; MIN = 30; TOTAL = 10 * 60 * FPS
ly = np.isin(LB, [4, 5]) & (SC == B); c = np.flatnonzero(np.diff(np.r_[0, ly.astype(int), 0]) != 0)
per = [(a, b) for a, b in zip(c[::2], c[1::2]) if RC[a] == RC[b-1] and (b - a) / FPS >= MIN]
def steady1(p):
    w = int(W * FPS); cs = np.cumsum(np.r_[np.zeros((1, 3)), p], 0); i = np.arange(len(p)); lo = np.maximum(i + 1 - w, 0)
    cl = ((cs[i + 1] - cs[lo]) / (i + 1 - lo)[:, None]).argmax(1); cur = -1; cand = -1; n = 0; o = np.empty(len(p), int)
    for t in range(len(p)):
        if cl[t] == cur: cand = -1; n = 0
        else:
            if cl[t] == cand: n += 1
            else: cand = cl[t]; n = 1
            if n >= (Ho if cur == 2 else H) * FPS or cur == -1 and n >= FPS: cur = cand; cand = -1; n = 0
        o[t] = cur
    return o
marks = [60, 120, 180, 300, 600]; ok = {m: [] for m in marks}; contrast = {m: [] for m in marks}; pres = {m: [] for m in marks}; unbroken = []; first_break = []
for a, b in per:
    r0 = np.flatnonzero(RC == RC[a])[0]; body = PX[a + 3 * FPS:b]              # skip the first 3 s (still settling)
    loop = np.concatenate([body, body[::-1]]); reps = int(np.ceil(TOTAL / len(loop))) + 1
    seq = np.concatenate([PX[r0:a + 3 * FPS]] + [loop] * reps)[: (a + 3 * FPS - r0) + TOTAL]
    d, _ = live_diff(seq); rep = steady1(predict(nets, d))[a - r0:]; dd = d[a - r0:]
    f = np.flatnonzero(rep == 2)
    if len(f) == 0:
        for m in marks: ok[m].append(False)
        unbroken.append(False); continue
    rest = rep[f[0]:]; unbroken.append(bool((rest == 2).all())); br = np.flatnonzero(rest != 2); first_break.append(br[0] / FPS if len(br) else np.nan)
    for m in marks:
        w = slice(m * FPS - 10 * FPS, m * FPS)                                   # the 10 s before each mark
        ok[m].append((rep[w] == 2).mean() > 0.9); contrast[m].append(np.median(np.sort(dd[w], 1)[:, -5:].mean(1))); pres[m].append(((dd[w] > T_PERSON).sum(1) >= 5).mean())
print('periods', len(per), '| reported lying without any break for the full 10 min:', int(np.sum(unbroken)), '| time of first break (s), where one happened:', np.round(np.sort([x for x in first_break if x == x]), 0)[:12])
for m in marks: print(f'at {m:>3} s: still reported lying in {np.mean(ok[m]):.2%} of periods | warmest pixels above background {np.median(contrast[m]):.2f} C | person still seen {np.mean(pres[m]):.2%}')
