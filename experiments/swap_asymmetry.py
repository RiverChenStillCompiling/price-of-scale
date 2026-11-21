"""False-alarm rate of the chronological cue-swap gate when every reference cue is scored without its own session.

Scores are independent, so the best of n scores is a max of n uniforms; the session sizes and reference sampling are
those of temporal.py. Usage: python swap_asymmetry.py data.json
"""
import sys, json, zlib
import numpy as np
from datetime import datetime
data = json.load(open(sys.argv[1]))
rng=np.random.default_rng(0); ALPHA=.05; KMAX=199
T=[8,16,32,64,128,256,512,1024,2048]
res={t:[] for t in T}; ratio={t:[] for t in T}; base={t:[] for t in T}
qs=[q for q in data if not q['question_id'].endswith('_abs') and zlib.crc32(q['question_id'].encode())%2==1]
for q in qs:
    d=q['haystack_dates']
    o=sorted(range(len(d)),key=lambda k:(datetime.strptime(d[k][:10],'%Y/%m/%d'),d[k][-5:],k))
    ssn=[]
    for pos,k in enumerate(o):
        ssn+= [pos]*sum(t['role']=='user' for t in q['haystack_sessions'][k])
    ssn=np.array(ssn); up=np.unique(ssn); starts={p:int(np.argmax(ssn==p)) for p in up}
    for t in T:
        for p in [p for p in sorted(starts) if starts[p]>=t][:3]:
            n=starts[p]; k=min(KMAX,n)
            if (k+1)*ALPHA<1: continue
            for _ in range(60):
                r=rng.choice(n,size=k,replace=False)
                sz=np.bincount(ssn[:n],minlength=ssn.max()+1)
                Np=np.maximum(n-sz[ssn[r]],1)
                t0=rng.exponential()/n; tk=rng.exponential(size=k)/Np
                res[t].append((1+(tk<=t0).sum())/(k+1)<=ALPHA)
                tb=rng.exponential(size=k)/n
                base[t].append((1+(tb<=t0).sum())/(k+1)<=ALPHA)
                ratio[t].append(np.mean(n/Np))
print('target  sims  mean N/Np  FA_asym  FA_sym')
for t in T:
    if res[t]: print(f'{t:6d} {len(res[t]):6d} {np.mean(ratio[t]):8.3f} {np.mean(res[t]):8.4f} {np.mean(base[t]):8.4f}')
