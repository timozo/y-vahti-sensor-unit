"""Shared pieces for the steadiness test: a background a live Sensor Unit could compute, and the tiny network."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
T_PERSON, A_DOWN, A_UP, A_FROZEN = 1.5, 0.10, 0.02, 1.0 / (8 * 1800)
def dilate(m):
    m = m.reshape(24, 32); o = m.copy()
    o[1:] |= m[:-1]; o[:-1] |= m[1:]; o[:, 1:] |= m[:, :-1]; o[:, :-1] |= m[:, 1:]
    o[1:, 1:] |= m[:-1, :-1]; o[:-1, :-1] |= m[1:, 1:]; o[1:, :-1] |= m[:-1, 1:]; o[:-1, 1:] |= m[1:, :-1]
    return o.reshape(-1)
def live_diff(px, bg=None):
    """Causal background. Uses only past frames. Warm pixels (a person) are frozen, apart from a very slow leak."""
    out = np.empty_like(px)
    bg = px[:8].mean(0).copy() if bg is None else bg.copy()
    for t in range(len(px)):
        d = px[t] - bg; out[t] = d
        person = dilate(d > T_PERSON)
        rate = np.where(person, A_FROZEN, np.where(d < 0, A_DOWN, A_UP))
        bg += rate * d
    return out, bg
def prep(d):
    return Fn.pad(torch.tensor(np.clip(d, -2, 12) / 5.0, dtype=torch.float32).reshape(-1, 1, 24, 32), (0, 0, 4, 4))
class Net(nn.Module):
    def __init__(s, c=12):
        super().__init__()
        s.c1 = nn.Conv2d(1, c, 3, padding=1); s.c2 = nn.Conv2d(c, 2*c, 3, padding=1); s.c3 = nn.Conv2d(2*c, 2*c, 3, padding=1); s.fc = nn.Linear(4*c, 3)
    def forward(s, x):
        x = Fn.relu(s.c1(x)); x = Fn.max_pool2d(Fn.relu(s.c2(x)), 2); x = Fn.relu(s.c3(x))
        return s.fc(torch.cat([x.amax((2, 3)), x.mean((2, 3))], 1))
def predict(nets, d):
    X = prep(d); ps = []
    with torch.no_grad():
        for net in nets:
            net.eval(); ps.append(torch.cat([net(X[i:i+4096]).softmax(1) for i in range(0, len(X), 4096)]).numpy())
    return np.mean(ps, 0)
