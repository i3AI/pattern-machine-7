from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s445',here.parent/'445/run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from pm7.integrated.r447.loop import Loop

def evaluate(log,idx):
    avg=log[:,4:10].mean(0)
    tail=np.stack([log[(log[:,1]==j)&(log[:,2]>=log[:,3]-8),4:10].mean(0) for j in range(3)])
    return [avg[idx]<=.85*avg[0],avg[idx]<=.90*avg[1],avg[idx]<=1.25*avg[4]+.02,*(tail[:,idx]<=1.1*tail[:,0])]

def run(r):
    bank=old.Continual(True)
    delta=0;log=[];examples=[]
    for t,(i,j,k,n,x,y,a,b,z,law) in enumerate(old.prev.world(r['seed'])):
        if i<6:
            h=old.prev.design(a,b)
            p,m,g=bank.predict(h)
            delta=max(delta,abs(((x@p[2]-y)**2).mean()-r['log'][t][16]))
            bank.learn(h,x,y,z,m)
            continue
        if not log:
            assert delta<1e-9 and len(bank.saved)==6
            learner=Loop(bank.saved,a,b)
        maps,up,trace=learner.step(x[:16],y[:16],(a,b))
        pred=x[32::2]@maps
        losses=((pred-y[32::2])**2).mean((1,2))
        log.append([i,j,k,n,*losses,*np.linalg.norm(up,axis=(1,2))/np.sqrt(8),np.linalg.norm(z)/np.sqrt(8)])
        if k in (0,1,n//2,n-1):
            examples.append(dict(i=i,j=j,k=k,x=x[32],target=y[32],seen=x[:16],truth=y[:16],maps=maps,pred=pred[:,0],up=up,trace=trace))
    log=np.array(log)
    assert np.isfinite(log).all()
    checks=[evaluate(log,k) for k in (2,3)]
    return dict(seed=r['seed'],delta=delta,weights=learner.w,log=log,examples=examples,checks=checks,
                viable=log[:,8].mean()<=.8*log[:,4].mean(),loop=all(checks[0]),shape=all(checks[1]))
if __name__=='__main__':
    data=json.loads((here.parent/'445/results.json').read_text())
    out=[run(r) for r in data]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
