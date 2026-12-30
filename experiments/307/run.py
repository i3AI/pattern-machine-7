from pathlib import Path
import numpy as np,sys,json,copy,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.evidence_v1 import Evidence
base=runpy.run_path(str(here.parent/'305/run.py'))
def run():
    seeds=range(30700,30720)
    z,d=map(np.stack,zip(*(base['stream'](s) for s in seeds)))
    net=Evidence(20)
    loss=np.zeros((1000,20,3,4));examples=[[] for _ in seeds]
    for i in range(1000):
        if i==400:
            paused=copy.deepcopy(net)
            ref=Evidence(20)
        if i==800:ref=paused
        models=[net] if i<400 else [net,ref]
        def combine(values):
            return np.concatenate((values[0],values[-1][:,:1]),axis=1)
        for m in models:m.start(z[:,i,0])
        prior=combine([m.prior for m in models])
        E=np.eye(8)
        ops=np.stack([E,-E] if 400<=i<800 else [np.roll(E,1,1),np.roll(E,-1,1)])[d[:,i]]
        loss[i,:,2]=((prior-ops[:,None])**2).mean((2,3))
        for t in range(1,24):
            pred=combine([m.predict() for m in models])
            y=z[:,i,t]
            error=((pred-y[:,None])**2).mean(-1)
            if t==1:
                loss[i,:,0]=error
                assert np.allclose(pred,(z[:,i,0,None,None]@prior)[:,:,0].clip(-1,1))
                if i in (399,400,799,800,801,819,999):
                    for j in range(20):
                        examples[j].append(dict(segment=i+1,input=z[j,i,0],pred=pred[j],target=y[j],choice=d[j,i],maps=prior[j]))
            else:loss[i,:,1]+=error/22
            if i in (10,400,799,800,999) and t in (2,12,23):
                X=z[0,i,:t-1];Y=z[0,i,1:t]
                expected=np.linalg.solve(X.T@X+.05*E,X.T@Y+.05*prior[0])
                assert np.allclose((z[0,i,t-1]@expected).clip(-1,1),pred[0])
            for m in models:m.observe(y)
        for m in models:
            old=m.prior[:,0].copy()
            targets=m.finish()
            X=z[:,i,:-1];Y=z[:,i,1:]
            residual=m.inv@X.transpose(0,2,1)@(Y-X@old)
            assert np.allclose(targets[:,0]-old,residual,atol=1e-8)
        if i<400:assert np.array_equal(loss[i,:,0,0],loss[i,:,0,3])
    windows=dict(initial=(300,400),new=(400,500),late=(700,800),early=(800,820),full=(800,1000),surprise=(800,801),rest=(801,820))
    rows=[]
    for j,s in enumerate(seeds):
        a={k:loss[u:v,j].mean(0) for k,(u,v) in windows.items()}
        late=a['late'];early=a['early']
        gain=late[0,0]<=.7*min(late[0,1:3])
        safe=early[0,0]<=1.2*early[0,1]+.002 and all(w[1,0]<=1.2*w[1,1]+.002 for w in (late,early))
        retain=all((w[:2,0]<=1.2*w[:2,3]+.002).all() for w in (late,early))
        rows.append(dict(seed=s,windows=a,examples=examples[j],passes=gain and safe,retained=retain,gain=gain,safe=safe))
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
