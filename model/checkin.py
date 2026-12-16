import numpy as np
Z=np.load('fir_full.npz',allow_pickle=True); LB,RC,SC=Z['LB'],Z['RC'],Z['SC']; FPS=8
def runs(mask):
    c=np.flatnonzero(np.diff(np.r_[0,mask.astype(int),0])!=0); return list(zip(c[::2],c[1::2]))
tot={}
for pre,A in (('lt1',1),('lt2',2)):
    rep=np.load(pre+'_rep2.npy'); test=SC!=A
    hours=test.sum()/FPS/3600
    print(f'== {pre}: trained on room {A}, tested on room {3-A}: {hours:.2f} h, {len(np.unique(RC[test]))} recordings')
    lab_h={k:((LB==v)&test).sum()/FPS/3600 for k,v in (('walk',1),('stand',2),('sit',3))}
    lyh=(np.isin(LB,[4,5])&test).sum()/FPS/3600
    print('   hours by label: lying %.2f sit %.2f walk %.2f stand %.2f'%(lyh,lab_h['sit'],lab_h['walk'],lab_h['stand']))
    for T in (60,180):
        ev={'true':0,'sit':0,'upright':0,'unclear':0}
        for rc in np.unique(RC[test]):
            i=np.flatnonzero(RC==rc); r=rep[i]; lb=LB[i]
            for a,b in runs(r==2):
                if (b-a)/FPS>=T:
                    w=lb[a:a+T*FPS]; fl=np.isin(w,[4,5]).mean(); fs=(w==3).mean(); fu=np.isin(w,[1,2]).mean()
                    # also what is the label at the moment the check-in fires
                    if fl>=0.5: ev['true']+=1
                    elif fs>=0.5: ev['sit']+=1
                    elif fu>=0.5: ev['upright']+=1
                    else: ev['unclear']+=1; print('      unclear window: rec',rc,'t',a/FPS,'lying %.2f sit %.2f upright %.2f'%(fl,fs,fu),'labels',np.unique(w,return_counts=True))
        # real lying periods long enough: was a check-in reached?
        need=0; got=0; late=[]
        for rc in np.unique(RC[test]):
            i=np.flatnonzero(RC==rc); r=rep[i]; lb=LB[i]
            for a,b in runs(np.isin(lb,[4,5])):
                if (b-a)/FPS>=T+10:
                    need+=1
                    # timer: length of the steady-lying run; reaches T inside [a, b]?
                    ok=False
                    for x,y in runs(r==2):
                        if y>a and x<b and (min(y,b)-max(x,a-5*FPS))/FPS>=T and x+T*FPS<=b: ok=True; late.append((x+T*FPS-a)/FPS-T)
                    got+=ok
        print(f'   T={T}s: check-ins fired {sum(ev.values())}: on real lying {ev["true"]}, on sitting {ev["sit"]}, on upright {ev["upright"]}, unclear {ev["unclear"]} | real lying periods >= {T+10}s: {need}, check-in reached in {got}')
        tot.setdefault(T,[]).append((hours,ev,need,got,lab_h['sit']))
    # sitting timer: sitting run of rep reaching 180 s
for T,v in tot.items():
    H=sum(x[0] for x in v); print(f'TOTAL T={T}: hours {H:.2f}', {k:sum(x[1][k] for x in v) for k in v[0][1]}, 'need',sum(x[2] for x in v),'got',sum(x[3] for x in v),'sit hours %.2f'%sum(x[4] for x in v))
