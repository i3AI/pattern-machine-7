import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.662.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def fit(X,Y,l=1):
    n=X.shape[-1]
    return np.linalg.lstsq(np.vstack([X,np.eye(n)*np.sqrt(l)]),np.vstack([Y,np.zeros((n,Y.shape[-1]))]),rcond=None)[0]
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k]
    for d,w in enumerate([24,96]):
        X,Y,I=m.world(k,w)
        rr=np.random.default_rng([662,k,w]);a=rr.uniform(.12,.45,w//2);a[:2]=[.26,.33]
        q=rr.normal(size=(64*264,w//2,2))[:,:2];u=q[0]
        cs=np.cos(a[:2]);sn=np.sin(a[:2]);seq=[u[:,0]]
        for z in q[1:]:
            u=.985*np.column_stack([u[:,0]*cs-u[:,1]*sn,u[:,1]*cs+u[:,0]*sn])+z*np.sqrt(1-.985**2);seq.append(u[:,0])
        ix=np.arange(64)[:,None]*264+np.arange(256)
        eq(Y,np.stack([np.array(seq)[ix+h,b] for b in [0,1] for h in [2,8]],2))
        assert np.all(ix[:-1,-1]+8<ix[1:,0])
        units=[m.Unit(I,j) for j in range(5)]+[m.Archive(w)]
        for t,(x,y) in enumerate(zip(X,Y)):
            b=t//32;v=slice(2*b,2*b+2);truth=y[:,v]
            z,p=[np.stack(h,1) for h in zip(*(u.predict(x) for u in units))]
            c=np.argmax(p[:,:,1:3],axis=2)
            loss=np.max(y[:,1:3],axis=1)[:,None]-y[np.arange(256)[:,None],c+1]
            eq(np.vstack([np.mean((p[:,:,j:j+2]-y[:,None,j:j+2])**2,axis=(0,2)) for j in (0,2)]+[loss.mean(0)]),H[d,t])
            for s in r['samples'][d]:
                if s['t']==t:
                    i=s['j'];eq(s['x'],x[i]);eq(s['z'],z[i]);eq(s['p'],p[i]);eq(s['y'],y[i]);eq(s['choice'],c[i])
            if t==32:frozen=[u.readers[0].w.copy() for u in units[:5]]
            rec=r['trace'][d][t];U=units[0]
            if t%32:
                losses=[]
                for h in range(9):
                    Z=z[:,0].copy()
                    if h:Z[:,(h-1)//2]=x@U.proposal[:,(h-1)%2]
                    losses.append(np.mean((Z[160:]@fit(Z[:160],truth[:160])-truth[160:])**2))
                eq(rec['loss'],losses)
                eq(rec['fee'],np.r_[0,U.cost[1-b].repeat(2)])
                assert rec['pick'][0]==np.argmin(np.array(losses)+rec['fee'])
            for j,u in enumerate(units[:5]):
                i=u.learn(x,b,truth,p[:,j,v],t%32==0)[0]
                assert i==rec['pick'][j]
                if t>=32:eq(u.readers[0].w,frozen[j])
            E=x@U.W;W=fit(E,truth);eq(U.readers[b].w,W)
            for h in range(4):
                q=E.copy();q[:,h]=0
                eq(rec['cost'][b][h],max(0,np.mean((q@W-truth)**2)-np.mean((E@W-truth)**2)))
            if t in (0,16,31,32,48,63):
                D=fit(x,np.sign(truth-p[:,0,v]),8);eq(U.proposal,D/np.linalg.norm(D,axis=0))
            units[-1].learn(x,b,truth)
    eq(r['cost'],np.vstack([H[:,a:b].mean(1).reshape(6,6) for a,b in [(48,64),(16,32),(32,40)]]))
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([662,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

