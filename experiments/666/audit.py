import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.666.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate([24,96]):
        X,C=m.world(k,w);nets=[m.Network(k,w,i) for i in range(5)]
        cases=r['data'][d];idx=np.arange(4)[:,None]*64+np.arange(32)
        rs=np.random.default_rng([666,k,w,2])
        for t,(xx,c) in enumerate(zip(X,C)):
            x=xx[:256];b=t//128%2
            target=c[np.arange(256)[:,None]+[2,8]*3,[0,0,2,2,4,4]]
            q=c[np.arange(256)+4,5,None]
            y=np.mean(c[idx+32,4]**2+c[idx+32,5]**2,1)[:,None]/2
            scores=[]
            for i,u in enumerate(nets):
                z,f,a,p,h=v=u.predict(x)
                if t>=256 and i==2:flip=rs.choice([-1,1],(4,1))
                if i==0 and t>=512:
                    if t%128==0:worst=0
                    worst=max(worst,np.max((y-p)**2))
                    if t%128==127:
                        item=cases[2*((t-512)//128)+1];eq(worst,(item['io'][0]['p']-item['y'])**2)
                for case in cases:
                    if case['t']!=t:continue
                    j=case['i'];l=idx[j,-1]
                    for key,val in dict(x=x[l],target=target[l],q=q[l,0],y=y[j,0]).items():eq(case[key],val)
                    for key,val in dict(z=z[l],f=f[l],a=a[j],p=p[j,0],h=h[l,0]).items():eq(case['io'][i][key],val)
                if k==0:
                    eq(a,np.c_[np.square(z[idx]).mean(1),np.ones(4)])
                    eq(h,z@u.probe.w);eq(p,a@u.slow.w)
                    if i<4:
                        W=u.sender.w.copy();e=np.zeros_like(z)
                        for j in [b]+([2] if t>=256 and i==3 else []):
                            l=u.fast[j].w;s=slice(2*j,2*j+2)
                            e+=np.sign(target[:,s]-f[:,s])@l.T/max(1,np.sum(l*l))
                        if t>=256 and i in [0,2]:
                            g=u.slow.w
                            sig=np.sign(y-p)*(flip if i==2 else 1)
                            e[idx]+=z[idx]*(sig@g[:-1].T)[:,None]*2/max(1,np.sum(g*g))
                scores.append([*[np.mean((target[:,j:j+2]-f[:,j:j+2])**2) for j in (0,2)],np.mean((y-p)**2) if t>=256 else 0,np.mean((q-h)**2) if t>=512 else 0])
                u.adapt(x,v,t,target,y,q)
                if k==0 and i<4:eq((u.sender.M+.1*np.eye(w))@(u.sender.w-W),.16*x.T@e/256)
            scores.append([np.mean(target[:,:2]**2),np.mean(target[:,2:4]**2),np.mean(y*y) if t>=256 else 0,np.mean(q*q) if t>=512 else 0])
            eq(H[d,t],np.transpose(scores))
        v=H[d].reshape(6,128,4,6)
        cost.extend([v[4:,:,2].mean((0,1)),v[5,:,3].mean(0),v[2:4,:,2].mean((0,1)),v[4,:,3].mean(0),*v[:,-32:,:2].mean(1).reshape(12,6)])
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,1])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([666,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

