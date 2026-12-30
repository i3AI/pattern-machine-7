from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prev437',here.parent/'437/run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from pm7.integrated.r438.response import Response

def blocks(seed,last):
    rng=np.random.default_rng([seed,438])
    def orth():
        q,r=np.linalg.qr(rng.normal(size=(8,8)))
        return q*np.sign(np.diag(r))
    change=orth()
    for t in range(896):
        if t in (0,512,768) or 640<=t<768:q=orth()
        y=rng.normal(size=(64,8))*np.sqrt(.19)
        truth=np.empty_like(y)
        for k in range(64):
            truth[k]=.9*(last@q)
            y[k]+=truth[k]
            last=y[k]
        yield y,truth
        q=q@change

def run(a,b,r):
    seed=r['seed'];assert a['seed']==b['seed']==seed
    net,delta=old.prev.prefix(a,b)
    net=old.fork(net,True)
    k=0
    for _,visit in old.prev.extension(seed):
        for y in visit:
            v,_=old.prev.observe(net,y,False)
            delta=max(delta,float(abs(np.array(v)-r['log'][k][-4:]).max()));k+=1
    assert k==len(r['log']) and delta<1e-10
    model=Response(net)
    log=[];examples=[]
    for t,(y,truth) in enumerate(blocks(seed,net.fast.previous.copy())):
        loss,state,w,d=model.step(y,t in (0,511,512,639,640,767,768,895))
        log.append(np.r_[loss,(y*y).mean(),((truth-y)**2).mean(),state,w])
        if d is not None:
            d.update(t=t,ideal=truth[0]);examples.append(d)
    z=np.array(log)
    means=np.stack([z[:512].mean(0),z[512:640].mean(0),z[640:768].mean(0),z[768:].mean(0)])
    _,a,b,c=means
    checks=[a[5]<=.75*a[0],a[5]<=.75*a[1],c[5]<=.75*c[0],c[5]<=.75*c[1],b[5]<=1.1*b[0]+.01]
    gains=[a[5]<=.9*a[6],a[5]<=.9*a[7]]
    return dict(seed=seed,delta=delta,log=log,means=means,examples=examples,checks=checks,gains=gains,
                passes=all(checks),advantage=all(gains))
if __name__=='__main__':
    data=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (434,435,437)]
    out=[]
    for args in zip(*data):
        r=run(*args);out.append(r);print(r['seed'],r['passes'],r['advantage'],flush=True)
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
