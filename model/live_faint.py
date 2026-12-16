"""No retraining: how do the trained networks cope when the person looks fainter, or when only the warmest parts show? Usage: live_faint.py <full.npz> <live.npy>"""
import sys, numpy as np, torch
from live import Net, predict
torch.set_num_threads(4)
Z = np.load(sys.argv[1]); LB, SC = Z['LB'], Z['SC']; D = np.load(sys.argv[2], mmap_mode='r'); CLS = np.full(11, -1); CLS[[1, 2]] = 0; CLS[3] = 1; CLS[[4, 5]] = 2; y = CLS[LB]
for pre, A in (('lt1', 1), ('lt2', 2)):
    nets = []
    for k in range(3):
        n = Net(); n.load_state_dict(torch.load(f'{pre}_net{k}.pt')); nets.append(n)
    i = np.flatnonzero((SC != A) & (y >= 0))[::4]; d = np.asarray(D[i]); yt = y[i]
    def show(tag, x):
        q = predict(nets, x).argmax(1); print(f'{pre} {tag:<34} lying_found {(q[yt==2]==2).mean():.2f} calls_right {(yt[q==2]==2).mean() if (q==2).any() else float("nan"):.2f} lying_called_upright {(q[yt==2]==0).mean():.2f} sitting_called_lying {(q[yt==1]==2).mean():.2f}')
    show('as recorded', d)
    for f in (0.7, 0.5, 0.3): show(f'person {int(f*100)} % as warm', d * f)
    for f in (2.0, 3.0): show(f'person {f:.0f}x as warm', d * f)
    mx = d.max(1, keepdims=True)
    for f in (0.5, 0.7): show(f'only parts above {int(f*100)} % of the warmest', np.where(d >= f * mx, d, np.minimum(d, 0.3)))
