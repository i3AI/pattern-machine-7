import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.646.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    g,refs,R,X,Y,I,law,ph=m.source(k)
    eq(law,r['law']);eq(ph,r['phase'])
    live=np.random.default_rng([646,k,1]).integers(2,size=4096);live[1536:]=k%2
    from pm7.integrated.r641.correct import Ties,sufficient,solve
    a=k%2;ties=Ties(256,refs[a]);seq=[];slots=np.array(r['slots'])
    assert np.all(law[:,3]==0)
    for j in range(3):
        start=np.where(np.diff(law[:,j]))[0]+1
        assert 1664<=start[0]<1856 and np.all((np.diff(start)>=160)&(np.diff(start)<=287))
        for n,t in enumerate(start):
            assert (ph[t:t+32,j]==(1 if not n else 3 if n%2 else 2)).all()
    for t in range(4096):
        if live[t]!=a:seq=[];continue
        seq.append(solve(ties.routing()[0].astype(float)@sufficient(X[a,t],Y[a,t])))
        ties.update(X[a,t],Y[a,t])
    seq=np.array(seq);start=4096-len(seq)
    if np.max(np.diff(np.r_[-1,np.where(live[:start]!=a)[0]]))<=24:
        for j in [0,7]:
            S=np.zeros((6,2,4,8));F=np.zeros((6,2,4,4));last=np.zeros(6,int);count=last.copy()
            def scores(z):
                v=np.median(((z[:-1]@F[:,0]-z[1:])**2).sum(2),axis=1)
                v[last==0]=np.inf
                return v
            for t in range(24,len(seq)):
                if t%24==0:
                    z=seq[t-24:t,j];err=scores(z);fresh=min(err)>.20
                    idx=last.argmin() if fresh else err.argmin()
                    if fresh:S[idx]=0;count[idx]=0
                    last[idx]=t;count[idx]+=1
                    for h,lag in enumerate([1,8]):
                        S[idx,h]+=z[:-lag].T@np.column_stack([z[:-lag],z[lag:]])/(24-lag)
                        A=S[idx,h];F[idx,h]=np.linalg.solve(A[:,:4]+.002*count[idx]*np.eye(4),A[:,4:])
                v=scores(seq[t-9:t,j])
                assert v[slots[t+start,j]]<min(v)+1e-8
    for l,s in enumerate(r['samples']):
        t=s['t'];d=a if l<8 else 1-a;eq(s['target'],Y[d,[t,t+1,t+8]]);eq(s['q'],X[d,[t,t+1,t+8]])
        eq(s['I'],I[a,t]);eq(s['x'],X[a,t,I[a,t]]);eq(s['y'],Y[a,t,I[a,t]])
        loss=(np.array(s['pred'])-np.array(s['target'])[:,None])**2
        if d==a:loss[0][:,I[a,t]]=0
        for j in range(4):eq(loss[:,:,g[d]==j].sum(2),Z[t,int(a!=d),:,j,:7])
    eq(Z[:,0,0,:,7].sum(1),248);eq(Z[:,1,:,:,7],64)
    eq(r['peak'],(Z[:,0,0,:,0].sum(1)/248).max())
    eq(r['cost'],m.aggregate(Z,ph))
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([646,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

