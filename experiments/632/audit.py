import sys,importlib,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.632.run')
from pm7.integrated.r632.select import *
from concurrent.futures import ProcessPoolExecutor
infer=importlib.import_module('experiments.631.audit').infer
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
def check(r):
    k=r['k'];stream=m.source(k);A,B=next(stream);u=Receiver(B)
    samples={v['t']:v for v in r['samples']}
    losses=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    weights=[]
    for t,(ids,a,y,j,order) in enumerate(stream):
        assert j==r['keys'][t] and sorted(order)==list(range(196)) and len(set(ids))==4
        assert all(i in (range(48) if t<768 else range(48,88) if t<1024 else range(88,112)) for i in ids)
        X=np.stack([m.old.patch(x)@A for x in a]);Q=X[-1];T=y.reshape(4,-1);I,H=order[:8],order[8:]
        out,F,p=u.issue(X[:3],T[:3],Q,I,T[-1,I])
        near=np.linalg.norm((a[:3]-a[-1]).reshape(3,-1),axis=1).argmin()
        preds=np.stack([*out,F[near],F[j]])
        eq(losses[t],np.mean((preds[:,H]-T[-1,H])**2,1))
        weights.append(p[:,j])
        if t in samples or t==768:
            if t in samples:
                v=samples[t]
                for key,value in dict(a=a,y=y,I=I,p=p,pred=preds.reshape(-1,14,14)).items():eq(v[key],value)
            for l,(b,C) in enumerate([(u.b.w,u.B.w),(u.r.w,B),getattr(u,'snapshot',(u.b.w,u.B.w)),(np.zeros(9),np.eye(9))]):
                U=np.stack([Q@infer(x,v,b,C)[0] for x,v in zip(X[:3],T[:3])]+[Q@b])
                s=np.exp(-np.sum((U[:,I]-T[3,I])**2,1)/.08);s/=s.sum()
                eq(p[l],s);eq(preds[[0,3,4,5][l]],s@U)
                if l==0:eq(U,F)
            eq(preds[1],Q@infer(Q[I],T[-1,I],np.zeros(9),np.eye(9))[0])
        if t==768:eq(out[0],out[4])
        if k==0 and t==701:
            def fn(w):
                b,C=w[:9],w[9:].reshape(9,4)
                res=propose(X[:3],T[:3],Q,I,T[3,I],b,C)
                g,h=backward(Q,I,H,T[3,H],b,C,res)
                return np.mean((res[0][H]-T[3,H])**2)/2,np.r_[g,h.ravel()]
            w=np.r_[u.b.w,u.B.w.ravel()]
            eq(fn(w)[1],[(fn(w+d)[0]-fn(w-d)[0])/2e-5 for d in np.eye(45)*1e-5])
        u.update(H,T[3,H])
    for i in range(8):
        ix=np.where(((np.array(r['keys'])==3)==(i>=4)) & ((np.arange(1152)-640)//128==i%4))[0]
        assert len(ix)==r['count'][i]
        eq(np.mean(losses[ix],0),r['cost'][i]);eq(np.mean(np.array(weights)[ix],0),r['weight'][i])
        assert r['samples'][2*i]['t']==ix[0] and r['samples'][2*i+1]['t']==ix[np.argmax(losses[ix,0]-losses[ix,1])]
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([632,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])
