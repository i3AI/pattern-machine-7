import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.638.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    samples={s['t']:s for s in r['samples']};a,b=np.triu_indices(128,1)
    S=np.zeros((128,128));R=S.copy();D=191/192
    for t,(group,x,y,I,H) in enumerate(m.source(k)):
        assert sorted(np.r_[I,H])==list(range(128));assert np.all(np.bincount(group)==32)
        if t%1024>=768:assert np.all(abs(x)==1)
        denom=192*(1-D**t) if t else 1
        l=S[a,b]>.5*denom;truth=group[a]==group[b]
        common=np.sum(l&truth);eq(Z[t,8:],[common/max(1,l.sum()),common/truth.sum()])
        if t==768:frozen=S/denom
        if t in samples or t in (0,767,768,1023,1024,1792,2047):
            q=S/denom;v=frozen if t>=768 else q
            preds=[]
            for h in H:
                def infer(w):
                    if not np.any(w):return 0.
                    w=np.sqrt(w/w.sum())
                    beta=np.linalg.lstsq(np.vstack([w[:,None]*x[I],np.sqrt(.002)*np.eye(4)]),np.r_[w*y[I],np.zeros(4)],rcond=None)[0]
                    return x[h]@beta
                preds.append([infer(q[h,I]>.5),infer(v[h,I]>.5),infer(R[h,I]>.5*denom),infer(np.ones(32)),infer(np.maximum(q[h,I],0)),0.,4*np.mean((x[I]@x[h])*y[I]),infer(group[I]==group[h])])
            pred=np.array(preds).T;eq(Z[t,:8],np.square(pred-y[H]).mean(1))
            if t in samples:
                s=samples[t]
                for name,value in dict(x=x,y=y,H=H,I=I,pred=pred,group=group,score=q[H[s['j']]]).items():eq(s[name],value)
        S*=D;S+=(x@x.T)*np.outer(y,y);R*=D;R+=np.outer(y,y)
    for i,ix in enumerate(m.groups()):
        eq(np.mean(Z[ix],0),r['cost'][i]+r['links'][i])
        assert r['samples'][i*2+1]['t']==ix[np.argmax(Z[ix,0]-Z[ix,3])]
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([638,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

