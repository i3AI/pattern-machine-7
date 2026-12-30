import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.653.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];X,src,o=m.stream(k)
    eq(src,r['src']);eq(o,r['order'])
    eq(X.reshape(192,-1,4).sum(1),m.source()[:,k].reshape(192,128,4).sum(1))
    H=np.load(m.here/'scores.npy')[k]
    states=np.zeros((6,6,2,21,21));dates=np.full((6,6),-1);last=np.zeros((2,21,21))
    def rows(v):
        return np.stack([np.stack([np.r_[1,v[i+offset].flatten(),v[i]] for i in range(4,62)]) for offset in [np.array([-4,-3,-2,-1]),np.array([-2,-1,1,2])]])
    def weights(v):
        return np.linalg.solve(v[...,:17,:17]+np.eye(17),v[...,:17,17:])
    for t,b in enumerate(X):
        train=rows(b[:64]);test=rows(b[64:]);g=train.transpose(0,2,1)@train
        j=[0,0,t%6,0,src[t],2*src[t]+o[t]];new=[False]*6
        for z in range(2):
            if not t:continue
            cand=np.stack([*states[z,:,0],last[0]])
            x=train[0,:,:17]
            if z==0:cost=np.linalg.norm(x@weights(cand)-train[0,:,17:],axis=(1,2))
            else:cost=np.linalg.norm(cand[:,:17,:17]/cand[:,0,0,None,None].clip(1)-x.T@x/58,axis=(1,2))
            i=min([i for i in range(7) if i==6 or dates[z,i]>=0],key=lambda v:cost[v])
            if i==6:
                i=dates[z].argmin();states[z,i]=last;new[z]=True
            j[z]=i
        eq(r['trace'][t],list(zip(j,new)))
        sel=(np.arange(6),j);w=weights(np.stack([*states[sel],last,g]))
        p=test[None,:,:,:17]@w
        eq(H[t],((p-test[None,:,:,17:])**2).mean((2,3)).T)
        for s in r['samples']:
            if s['t']==t:
                eq(s['pred'],p[:,:,0].transpose(1,0,2));eq(s['q'],test[:,0,:17]);eq(s['y'],b[68]);eq(s['chosen'],r['trace'][t])
        last=g+test.transpose(0,2,1)@test
        states[sel]+=last;dates[sel]=t
    for i in range(12):
        ts=[t for t in range(192) if t%48>=8 and src[t]==i%2 and [True,t>=96,o[t]==0,o[t]==1,o[t]!=o[t-1],o[t]==o[t-1]][i//2]]
        eq(r['cost'][2*i:2*i+2],H[ts].mean(0))
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([653,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

