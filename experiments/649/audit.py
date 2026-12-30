import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.649.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    g,refs,R,X,Y,I,law,_,M=m.source(k);eq(law,r['law'])
    live=np.random.default_rng([649,k,1]).integers(2,size=5632);live[1536:]=k%2
    a=k%2
    samples={}
    for i,s in enumerate(r['samples']):
        t=s['t'];d=a if i<4 else 1-a;J=I[a,t];samples[t]=s
        assert (law[t,1]!=law[t-1,1])==bool((i//2)%2)
        eq(s['I'],J);eq(s['x'],X[a,t,J]);eq(s['y'],Y[a,t,J])
        eq(s['w'][0],r['trace'][t-3584]);eq(s['q'],X[d,[t,t+1,t+8]])
        eq(s['target'],Y[d,[t,t+1,t+8]])
        loss=np.square(np.array(s['pred'])-np.array(s['target'])[:,None])
        if i<4:loss[0][:,J]=0
        for j in range(4):eq(loss[:,:,g[d]==j].sum(2),Z[t-3584,int(d!=a),:,j,:9])
    eq(Z[:,0,0,:,9].sum(1),248);eq(Z[:,1,:,:,9],64)
    eq(m.aggregate(Z,law),r['cost'])
    if k in (0,1):
        u=m.Recognize(refs);b=[m.Return(k),m.Return(k)];dummy=np.zeros(32,int)
        original={};U=np.zeros((5,32));V=U.copy()
        for t,j in enumerate(live):
            J=I[j,t];x=X[j,t];y=Y[j,t]
            F=u.mem[j].predictors(u.F[j],dummy)[0]
            if len(u.hist)>=2 and u.hist[-1][0]==u.hist[-2][0]==j:
                rec=b[j].high.encode(F[0],*[v.reshape(32,4) for _,v in u.hist[-2:]])
                original[t]=b[j].high.forecast(rec)[[0,4,3,5,0]]
            out=b[j].issue(u,j,x,J,y[J],F)
            if out is not None:
                states,w,cache,p=out
                mask,diff,base,selftarget=cache
                old=u.hist[-1][1].reshape(32,1,4)
                eq(diff,(old@(original[t-32]-F[0]))[:,:,0])
                if j==a:
                    eq(w[[0,3,4,5,6]],np.clip(U/(1+V),0,1))
                    if t in samples:
                        eq(p,samples[t]['p']);eq(states[:,0],samples[t]['st'])
                    v=diff@x.T;err=y-base@x.T
                    U*=191/192;V*=191/192
                    U[:4]+=np.sum(v[:4]*(err*mask),2)
                    U[4]+=np.sum(v[4]*(((selftarget-base)@x.T)*mask),1)
                    V+=np.sum(v*v*mask,2)
                b[j].update(x,y,cache)
            u.update(j,x,y,dummy)
            original.pop(t-32,None)
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([649,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

