"""Train 3 tiny nets on one room with the live-style background; save nets and per-frame probabilities for the
held-back recordings of that room and for every frame of the other room. Usage: live_train.py <full.npz> <live.npy> <train_scene> <out_prefix>"""
import sys, time, numpy as np, torch, torch.nn.functional as Fn
from live import Net, prep, predict
torch.set_num_threads(2)
Z = np.load(sys.argv[1]); LB, RC, SC = Z['LB'], Z['RC'], Z['SC']; D = np.load(sys.argv[2], mmap_mode='r'); A = int(sys.argv[3]); out = sys.argv[4]
CLS = np.full(11, -1); CLS[[1, 2]] = 0; CLS[3] = 1; CLS[[4, 5]] = 2      # walk, stand / sit / sleeping, falled (as in the first tests)
Y = CLS[LB]; recsA = np.unique(RC[SC == A]); val_recs = recsA[::5]
is_val = np.isin(RC, val_recs); tr = np.flatnonzero((SC == A) & ~is_val & (Y >= 0))[::4]
Xt = prep(np.asarray(D[tr])); Yt = torch.tensor(Y[tr]); print('train frames', len(tr), np.bincount(Y[tr]), 'val recs', len(val_recs), flush=True)
def augment(x):
    x = torch.rot90(x, np.random.randint(4), (2, 3))
    if np.random.rand() < 0.5: x = x.flip(3)
    if np.random.rand() < 0.5: x = x.flip(2)
    dx, dy = np.random.randint(-5, 6), np.random.randint(-5, 6); x = torch.roll(x, (dy, dx), (2, 3))
    if dx > 0: x[..., :dx] = 0
    if dx < 0: x[..., dx:] = 0
    if dy > 0: x[..., :dy, :] = 0
    if dy < 0: x[..., dy:, :] = 0
    x = x * torch.empty(len(x), 1, 1, 1).uniform_(0.6, 1.2)          # a fainter or stronger person
    return x + 0.03 * torch.randn_like(x)
EP = 16; nets = []; t = time.time()
w = torch.tensor(len(tr) / (3 * np.bincount(Y[tr], minlength=3)), dtype=torch.float32)
for k in range(3):
    torch.manual_seed(1000 * A + k); np.random.seed(1000 * A + k)
    net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-4); idx = np.arange(len(tr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP * ((len(idx) + 127) // 128))
    for ep in range(EP):
        np.random.shuffle(idx); net.train()
        for i in range(0, len(idx), 128):
            b = idx[i:i+128]; loss = Fn.cross_entropy(net(augment(Xt[b].clone())), Yt[b], weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    nets.append(net); torch.save(net.state_dict(), f'{out}_net{k}.pt'); print('net', k, 'done', round(time.time() - t), 's', flush=True)
ev = np.flatnonzero(is_val | (SC != A))
P = np.stack([predict([n], np.asarray(D[ev])) for n in nets])
np.savez(out + '_probs.npz', idx=ev, P=P.astype(np.float32), is_val=is_val[ev])
print('saved', P.shape, round(time.time() - t), 's')
