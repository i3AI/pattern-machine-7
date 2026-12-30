import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.668.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate([24,96]):
        X,C=m.world(k,w);nets=m.start(k,w)
        cases=r['data'][d];idx=np.arange(4)[:,None]*64+np.arange(32)
        initial=nets[0].sender.w.copy()
        binary=C[512:768].reshape(-1,6)
        assert set(np.unique(abs(binary)))=={.5,1.5}
        eq(abs(binary[:,::2]),abs(binary[:,1::2]))
        assert abs(np.mean(np.sign(binary[1:])!=np.sign(binary[:-1]))-.035)<.002
        assert np.mean(abs(C[768:])==.5)==0
        hist=[[] for u in nets];prev=[None]*6;P=[np.eye(6) for u in nets]
        for t,(xx,c) in enumerate(zip(X,C)):
            if t in (512,768):
                old=nets.copy();m.switch(nets,k,w)
                for i in [0,4,5]:assert nets[i] is old[i]
                for i in [1,2,3]:
                    eq(nets[i].sender.w,old[i].sender.w if i==2 else initial)
                    eq(nets[i].sender.M,np.eye(w));assert nets[i].gate.prev is None
                    if i==3:assert nets[i].fast is old[i].fast and nets[i].probe is old[i].probe and nets[i].slow is old[i].slow
                    else:
                        for l in nets[i].fast+[nets[i].slow,nets[i].probe]:assert not l.history
                        eq(nets[i].slow.w,0);eq(nets[i].probe.w,0)
            x=xx[:256];b=t//128%2
            target=c[np.arange(256)[:,None]+[2,8]*3,[0,0,2,2,4,4]]
            q=c[np.arange(256)+4,5,None]
            y=np.mean(c[idx+32,4]**2+c[idx+32,5]**2,1)[:,None]/2
            scores=[]
            for i,u in enumerate(nets):
                z,f,a,p,h=v=u.predict(x)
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
                scores.append([*[np.mean((target[:,j:j+2]-f[:,j:j+2])**2) for j in (0,2)],np.mean((y-p)**2) if t>=256 else 0,np.mean((q-h)**2) if t>=512 else 0])
                u.adapt(x,v,t,target,y,q)
            scores.append([np.mean(target[:,:2]**2),np.mean(target[:,2:4]**2),np.mean(y*y) if t>=256 else 0,np.mean(q*q) if t>=512 else 0])
            eq(H[d,t],np.transpose(scores))
        for t in (512,768):
            v=H[d,t:t+256]
            for z in [v[:16],v[16:48],v[96:128],v[-32:]]:cost.extend(z.mean(0))
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,1])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([668,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

