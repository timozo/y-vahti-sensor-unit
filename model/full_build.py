"""Build full-sequence arrays (all frames, 8 fps) per recording. Usage: full_build.py <repo_dir> <out.npz>"""
import sys, os, csv
import numpy as np, pandas as pd
repo, out = sys.argv[1], sys.argv[2]
lab = {}
with open(os.path.join(repo, 'labels', 'labels.csv'), newline='') as f:
    for row in csv.reader(f):
        row = [x for x in row if x != '']
        if row: lab[row[0]] = [(int(row[i]), int(row[i+1]), row[i+2].strip()) for i in range(1, len(row) - 2, 3)]
names = sorted(lab); NAMES = ['none','walk','stand','sit','sleeping','falled','falling','lying','sitdown','standup','active']
PX, LB, RC, SC, used = [], [], [], [], []
for ri, fn in enumerate(names):
    df = pd.read_csv(os.path.join(repo, 'data', fn))
    px = df[[c for c in df.columns if c.startswith('P')]].to_numpy(np.float32)
    if px.shape[1] != 768: print('skip', fn); continue
    y = np.zeros(len(px), np.int8)
    for a, b, c in lab[fn]:
        y[a:b] = NAMES.index(c) if c in NAMES else 10
    PX.append(px); LB.append(y); RC.append(np.full(len(px), ri, np.int16)); SC.append(np.full(len(px), int(fn.split('_')[3]), np.int8))
np.savez(out, PX=np.concatenate(PX), LB=np.concatenate(LB), RC=np.concatenate(RC), SC=np.concatenate(SC), names=np.array(names), labnames=np.array(NAMES))
print('frames', sum(map(len, PX)), 'recordings', len(PX))
