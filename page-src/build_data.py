"""Export three unseen-room recordings, the six nets and the reference probabilities for the Sensor Unit page."""
import sys, json, base64, numpy as np, torch
sys.path.insert(0, '.')
W = './'          # folder with the prepared dataset arrays and the trained networks
Z = np.load(W + 'fir_full.npz'); LB, RC, SC = Z['LB'], Z['RC'], Z['SC']; names = [str(x) for x in Z['names']]
D = np.load(W + 'fir_live.npy', mmap_mode='r'); TR = np.load(W + 'travel.npy')
CLS = np.full(11, 3); CLS[0] = -1; CLS[[1, 2]] = 0; CLS[3] = 1; CLS[[4, 5]] = 2
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
def person(dd):
    mk = dd > 1.5; lab = np.zeros((24, 32), int); n = 0
    for r0 in range(24):
        for c0 in range(32):
            if mk[r0, c0] and not lab[r0, c0]:
                n += 1; st = [(r0, c0)]; lab[r0, c0] = n
                while st:
                    a, b = st.pop()
                    for da in (-2, -1, 0, 1, 2):
                        for db in (-2, -1, 0, 1, 2):
                            u, v = a + da, b + db
                            if 0 <= u < 24 and 0 <= v < 32 and mk[u, v] and not lab[u, v]: lab[u, v] = n; st.append((u, v))
    return lab == (np.argmax(np.bincount(lab[lab > 0])) if n else -1)
RECS = [(2, 'lt2', 1, 3), (95, 'lt1', 2, 2), (73, 'lt1', 2, 2)]      # rec, nets, room, smoothing window (s)
out = {'recs': [], 'nets': {}}; ref = {}
for rec, pre, room, win in RECS:
    m = np.flatnonzero(RC == rec); assert SC[m[0]] == room
    d = np.asarray(D[m]); q = np.round((np.clip(d, -2, 12) + 2) / 14 * 255).astype(np.uint8)
    dq = q.astype(np.float32) / 255 * 14 - 2
    truth = CLS[LB[m]]; rep = np.load(W + pre + '_rep2.npy')[m]
    ex = []
    for k in (0, 1, 2):
        cand = []
        for i in np.flatnonzero(truth == k)[::8]:
            mk = person(dq[i].reshape(24, 32)); r_, c_ = np.nonzero(mk)
            if len(r_) and r_.min() > 1 and r_.max() < 22 and c_.min() > 1 and c_.max() < 30: cand.append((len(r_), int(i)))
        cand.sort(); ex.append(cand[len(cand) // 2][1])
    out['recs'].append(dict(rec=int(rec), file=names[rec], room=int(room), nets=pre, win=win, n=len(m), frames=b64(q),
        raw=''.join('0123456789a'[v] for v in LB[m]), rep=''.join('n012'[v + 1] for v in rep),
        moving=''.join('1' if v > 2 else '0' for v in TR[m]), ex=ex))
    ref[str(rec)] = np.load(W + pre + '_Pall.npy').mean(0)[m].astype(np.float32)
    print(rec, len(m), 'agree', (rep[(truth >= 0) & (truth < 3)] == truth[(truth >= 0) & (truth < 3)]).mean().round(3), 'examples at s', [e / 8 for e in ex])
for pre in ('lt1', 'lt2'):
    nets = []
    for k in range(3):
        sd = torch.load(W + f'{pre}_net{k}.pt', map_location='cpu')
        if not isinstance(sd, dict): sd = sd.state_dict()
        order = ['c1.weight', 'c1.bias', 'c2.weight', 'c2.bias', 'c3.weight', 'c3.bias', 'fc.weight', 'fc.bias']
        flat = np.concatenate([sd[o].numpy().astype(np.float32).ravel() for o in order]); assert len(flat) == 8091, len(flat)
        nets.append(b64(flat))
    out['nets'][pre] = nets
out['labnames'] = [str(x) for x in Z['labnames']]
json.dump(out, open('data.json', 'w'), separators=(',', ':'))
np.savez('ref.npz', **ref)
import os; print('data.json MB', os.path.getsize('data.json') / 1e6)
