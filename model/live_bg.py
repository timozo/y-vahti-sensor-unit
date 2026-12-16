"""Compute the live-style background difference for every recording. Usage: live_bg.py <fir_full.npz> <out.npy>"""
import sys, numpy as np, time
from live import live_diff
Z = np.load(sys.argv[1]); PX, RC, LB = Z['PX'], Z['RC'], Z['LB']
D = np.empty_like(PX); t = time.time()
for r in np.unique(RC):
    m = np.flatnonzero(RC == r); D[m], _ = live_diff(PX[m])
np.save(sys.argv[2], D)
# offline background for comparison (what the first tests used)
print('done', time.time() - t, 's')
for k, n in ((1, 'walk'), (3, 'sit'), (4, 'sleeping'), (5, 'falled')):
    x = D[LB == k]; print(n, 'median max above bg', np.median(x.max(1)).round(2), 'pixels >1.5:', np.median((x > 1.5).sum(1)), 'share frames with >=5 px', ((x > 1.5).sum(1) >= 5).mean().round(4))
