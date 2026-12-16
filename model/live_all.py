"""Probabilities for every frame from one direction's nets, plus the warm spot's travel. Usage: live_all.py <full.npz> <live.npy> <prefix>"""
import sys, numpy as np, torch
from live import Net, predict
torch.set_num_threads(2)
Z = np.load(sys.argv[1]); RC = Z['RC']; D = np.load(sys.argv[2]); pre = sys.argv[3]
nets = []
for k in range(3):
    n = Net(); n.load_state_dict(torch.load(f'{pre}_net{k}.pt')); nets.append(n)
P = np.stack([predict([n], D) for n in nets]).astype(np.float32)
import os
if not os.path.exists('travel.npy'):
    m = D > 1.5; w = np.where(m, D, 0); s = w.sum(1); yy, xx = np.divmod(np.arange(768), 32)
    cx = np.where(m.sum(1) >= 5, (w * xx).sum(1) / np.maximum(s, 1e-6), np.nan); cy = np.where(m.sum(1) >= 5, (w * yy).sum(1) / np.maximum(s, 1e-6), np.nan)
    tr = np.zeros(len(D), np.float32)
    for r in np.unique(RC):
        i = np.flatnonzero(RC == r); x, y = cx[i], cy[i]
        def sm(v):                                     # 1 s causal mean, ignoring gaps
            ok = ~np.isnan(v); c = np.cumsum(np.r_[0, np.where(ok, v, 0)]); n = np.cumsum(np.r_[0, ok]); j = np.arange(len(v)); lo = np.maximum(j - 7, 0)
            return (c[j + 1] - c[lo]) / np.maximum(n[j + 1] - n[lo], 1)
        x, y = sm(x), sm(y); d = np.hypot(x[16:] - x[:-16], y[16:] - y[:-16]); tr[i[16:]] = d   # pixels travelled in the last 2 s
    np.save('travel.npy', tr)
np.save(pre + '_Pall.npy', P); print('saved', P.shape)
