import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.644.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    g,refs,R,X,Y,I=m.source(k)
    live=np.random.default_rng([643,k,1]).integers(2,size=3072)
    live[1536:2048]=1;live[2048:2560]=0
    from pm7.integrated.r641.correct import Ties,posterior,sufficient,solve
    links=[Ties(256,v) for v in refs];zs=[]
    samples={s['t']:s for s in r['samples']}
    for t,a in enumerate(live):
        x=X[a,t];y=Y[a,t];J=I[a,t];L=links[a].routing()[0]
        if t in samples:
            s=samples[t];d=a if t<1536 or t>=2560 else 1-a
            def fit(b,d,h):
                ix=np.arange(max(0,t-h));ix=ix[(live[ix]==b)&(live[ix+h]==d)]
                if not len(ix):return np.zeros((128,128))
                z=np.array(zs);A=z[ix];B=z[ix+h]
                return np.linalg.solve(A.T@A+np.eye(128),A.T@B)
            def direct(d,h):return zs[-1]@fit(live[t-1],d,h) if t else np.zeros(128)
            prior=direct(a,1).reshape(32,4);S=L[:,J].astype(float)@sufficient(x[J],y[J])
            raw=posterior(S,np.zeros_like(prior),.25)[0]
            conditioned=posterior(S,prior,.0025)[0];v=np.stack([.9*conditioned+.1*raw,prior,raw]).reshape(3,128)
            eq(v,s['v']);eq(s['I'],J);eq(s['x'],x[J]);eq(s['y'],y[J])
            _,idx,ok=links[d].routing()
            for j,h in enumerate([0,1,8]):
                if h:P=v@fit(a,d,h)
                else:P=v if a==d else np.tile(direct(d,1),(3,1))
                states=np.vstack([P,direct(d,h+1),np.zeros(128)])
                pred=(states.reshape(5,32,4)[:,idx]*X[d,t+h]).sum(2)*ok
                eq(pred,s['pred'][j]);eq(s['target'][j],Y[d,t+h])
                e=(pred-Y[d,t+h])**2
                if j==0 and a==d:e=np.delete(e,J,axis=1)
                eq(Z[t,int(d!=a),j],e.mean(1))
        zs.append(solve(L.astype(float)@sufficient(x,y)).ravel());links[a].update(x,y)
    eq(r['peak'],Z[:,0,0,0].max());assert r['arg']==Z[:,0,0,0].argmax()
    for i,t in enumerate([0,1024,1536,2048,2560]):
        eq(Z[t:t+512,int(i in (2,3))].mean(0),r['cost'][3*i:3*i+3])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([644,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

