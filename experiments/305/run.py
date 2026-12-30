from pathlib import Path
import numpy as np,sys,json,copy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.loop_v1 import Loop
def stream(s):
    rng=np.random.default_rng(s)
    d=((np.arange(1000)+rng.integers(4))%4)//2
    x=rng.uniform(-.8,.8,(1000,8))
    t=np.arange(24)[None,:,None]
    ix=(np.arange(8)-t*(1-2*d[:,None,None]))%8
    z=x[np.arange(1000)[:,None,None],ix]
    z[400:800]=x[400:800,None]*(-1.)**(t*d[400:800,None,None])
    assert np.array_equal(z[:,0],x) and np.array_equal(d[:200],d[800:])
    return (z+rng.normal(0,.03,z.shape)).clip(-1,1),d
def run():
    seeds=range(30500,30520)
    z,d=map(np.stack,zip(*(stream(s) for s in seeds)))
    net=Loop(seeds)
    loss=np.empty((1000,2,20,2,5));records=[[] for s in seeds]
    for i in range(1000):
        if i==400:
            paused=copy.deepcopy(net)
            ref=Loop(seeds)
        if i==800:ref=paused
        models=[net] if i<400 else [net,ref]
        for m in models:m.start(z[:,i,0])
        if i>=400:
            assert np.array_equal(net.bottom.units.last,ref.bottom.units.last)
        for t in range(1,24):
            pred=np.stack([m.predict() for m in models],axis=1)
            target=z[:,i,t]
            err=((pred-target[:,None,None])**2).mean(-1)
            if t==1:
                loss[i,0]=err
                if i in (399,400,799,800,819,999):
                    for j in range(20):
                        records[j].append(dict(segment=i+1,input=z[j,i,0],prior=[m.prior[j] for m in models],pred=pred[j],target=target[j],choice=d[j,i]))
            elif t==2:loss[i,1]=err/22
            else:loss[i,1]+=err/22
            for m in models:m.learn(target,d[:,i])
        for m in models:m.finish(target,d[:,i])
        if i==400:
            assert np.array_equal(paused.bottom.units.weights,reference_weights)
        if i==399:reference_weights=net.bottom.units.weights.copy()
    windows=dict(initial=(300,400),new=(400,500),late=(700,800),early=(800,820),full=(800,1000))
    rows=[]
    for j,s in enumerate(seeds):
        a={k:loss[u:v,:,j].mean(0) for k,(u,v) in windows.items()}
        def retained(m):
            return all((a[k][:,0,m]<=1.2*a[k][:,1,m]+.002).all() for k in ('late','early'))
        gain=all(a[k][0,0,0]<=.7*a[k][0,0,1] for k in ('late','early'))
        rows.append(dict(seed=s,windows=a,examples=records[j],passes=retained(0) and gain,retained=retained(0),label=retained(4),fresh=a['late'][0,1,0]<=.7*a['late'][0,1,1],gain=gain))
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
