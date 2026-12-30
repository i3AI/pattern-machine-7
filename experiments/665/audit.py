import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.665.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate([24,96]):
        X,C=m.world(k,w);net=m.System(k,w);cases=r['data'][d]
        assert net.fast[1].mode==1 and len(net.fast[1].layers)==1
        for t,(xx,c) in enumerate(zip(X,C)):
            x=xx[:256];b=(t//128)%2
            vals,f=net.observe(x);f=np.stack(f,1)
            target=c[np.arange(256)[:,None]+[2,8,2,8],[0,0,2,2]]
            eq(H[d,t,2,:6],[np.mean((v[:,j:j+2]-target[:,j:j+2])**2) for v in [f[:,0],f[:,1],np.zeros_like(target)] for j in (0,2)])
            if t>=256:
                a,p=net.forecast(x,c[:256],vals)
                idx=np.arange(4)[:,None]*64+np.arange(32)
                y=np.stack([np.mean(c[idx+32,j:j+2]**2,(1,2)) for j in (0,2)],1)
                eq(H[d,t,:2],np.mean((p-y[:,None])**2,0).T)
                if t%128==0:worst=0
                worst=max(worst,((p[:,0]-y)**2).mean(1).max())
                if t%128==127:
                    item=cases[2*(t//128-2)+1];eq(worst,np.mean((np.array(item['p'][0])-item['y'])**2))
                if k==0 or any(item['t']==t for item in cases):
                    signals=[vals[0][-1],vals[1][-1],x,x@net.fixed,vals[0][-1],c,x[:,:0]]
                    for i,z in enumerate(signals):
                        v=z[idx[:,-1]]**2 if i==4 else np.square(z[idx]).mean(1)
                        eq(a[i],np.c_[v,np.ones(4)]);eq(p[:,i],a[i]@net.slow[i].w)
                    for item in cases:
                        if item['t']!=t:continue
                        j=item['i'];h=64*j+31
                        for key,value in dict(x=x[h],z=[v[-1][h] for v in vals],f=f[h],target=target[h],p=p[j],y=y[j]).items():eq(item[key],value)
                        for i,v in enumerate(a):eq(item['a'][i],v[j])
                old=[l.w.copy() for l in net.slow];net.learn(a,p,y)
                if k==0:
                    for i,l in enumerate(net.slow):eq((l.M+.1*np.eye(len(l.w)))@(l.w-old[i]),.04*a[i].T@np.sign(y-p[:,i]))
            else:assert net.slow is None
            for i,u in enumerate(net.fast):
                frozen=u.readers[1-b].w.copy()
                u.adapt(vals[i],target[:,2*b:2*b+2],f[:,i],b)
                eq(frozen,u.readers[1-b].w)
                if i:assert np.array_equal(u.layers[0].P,np.eye(4))
        a=H[d].reshape(6,128,3,7)
        cost.extend([a[4:,:,:2].mean((0,1,2)),a[2:4,:,:2].mean((0,1,2)),*a[4:,:,:2].mean((0,1)),*a[:,-32:,2].mean(1)])
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,2])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([665,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

