import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.663.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def fit(X,Y,l=1):
    n=X.shape[-1]
    return np.linalg.lstsq(np.vstack([X,np.eye(n)*np.sqrt(l)]),np.vstack([Y,np.zeros((n,Y.shape[-1]))]),rcond=None)[0]
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k]
    for d,w in enumerate([24,96]):
        X,Y,I=m.world(k,w)
        rr=np.random.default_rng([663,k,w]);a=rr.uniform(.12,.45,w//2);a[:2]=[.26,.33]
        q=rr.normal(size=(256*264,w//2,2))[:,:2];u=q[0]
        cs=np.cos(a[:2]);sn=np.sin(a[:2]);seq=[u[:,0]]
        for z in q[1:]:
            u=.985*np.column_stack([u[:,0]*cs-u[:,1]*sn,u[:,1]*cs+u[:,0]*sn])+z*np.sqrt(1-.985**2);seq.append(u[:,0])
        ix=np.arange(256)[:,None]*264+np.arange(256)
        eq(Y,np.stack([np.array(seq)[ix+h,b] for b in [0,1] for h in [2,8]],2))
        assert np.all(ix[:-1,-1]+8<ix[1:,0])
        par=m.parameters(k,w);units=[m.Stack(par,i) for i in range(8)];arc=m.Archive(w)
        seen=[]
        for t,(x,y) in enumerate(zip(X,Y)):
            b=t//128
            if t==128:
                frozen=[a.readers[0].w.copy() for a in units]
                mats=[np.linalg.multi_dot([z.w for z in a.layers]+[a.readers[0].w]) for a in units]+[arc.W[:,:2].copy()]
                for a in units:a.lock()
                for i,z in enumerate(units[0].layers):
                    U=np.linalg.svd(np.vstack([v[i] for v in seen[-8:]]),full_matrices=False)[2][:2]
                    eq(z.P,np.eye(z.w.shape[1])-U.T@U)
            vals,p=zip(*(a.predict(x) for a in units))
            p=np.stack([*p,arc.predict(x)[1]],1)
            c=np.argmax(p[:,:,1:3],axis=2)
            loss=np.max(y[:,1:3],axis=1)[:,None]-y[np.arange(256)[:,None],c+1]
            f=np.stack([x@a for a in mats],1) if b else p[:,:,:2]
            eq(np.vstack([np.mean((p[:,:,j:j+2]-y[:,None,j:j+2])**2,axis=(0,2)) for j in (0,2)]+[loss.mean(0),np.mean((p[:,:,:2]-f)**2,(0,2)),np.mean((y[:,None,:2]-f)**2,(0,2))]),H[d,t])
            if b:eq(p[:,4,:2],f[:,4])
            for s in r['samples'][d]:
                if s['t']==t:
                    i=s['j'];eq(s['x'],x[i]);eq(s['z'],[v[-1][i] for v in vals]);eq(s['p'],p[i]);eq(s['y'],y[i]);eq(s['choice'],c[i]);eq(s['lower'],vals[0][1][i]);eq(s['before'],f[i])
            truth=y[:,b*2:b*2+2]
            layers=units[0].layers+[units[0].readers[b]]
            signals=[np.sign(truth-p[:,0,2*b:2*b+2])]
            for z in layers[:0:-1]:signals.insert(0,signals[0]@z.w.T/max(1,np.linalg.norm(z.w)**2))
            if not b:seen.append(signals[:2])
            old=[z.w.copy() for z in layers]
            for i,a in enumerate(units):
                a.update(vals[i],truth,p[:,i],b)
                if b:eq(a.readers[0].w,frozen[i])
            arc.learn(x,b,truth)
            for z,v,h,g in zip(layers,vals[0],signals,old):
                eq((z.M+.1*np.eye(len(g)))@(z.w-g),.16*(v.T@h@z.P)/256)
                if b:eq((z.w-g)@(np.eye(len(z.P))-z.P),0)
    eq(r['cost'],np.vstack([H[:,a:b].mean(1).reshape(10,9) for a,b in [(224,256),(96,128),(128,160)]]))
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([663,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

