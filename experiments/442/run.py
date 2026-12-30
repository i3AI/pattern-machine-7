from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s439',here.parent/'439/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r442.reuse import Reuse

def stream(seed,t):
    orth=prev.orth
    old=np.random.default_rng([seed,441])
    laws=[orth(np.random.default_rng([seed,438])),orth(old),orth(old)]
    r=np.random.default_rng([seed,442])
    q=orth(r);last=r.normal(size=8)
    def block():
        nonlocal last
        y=r.normal(size=(64,8))*np.sqrt(.19)
        for i in range(64):
            y[i]+=.9*(last@q);last=y[i]
        return y@t
    initial=last@t;first=block()
    visits=[]
    for _ in range(8):
        for j in r.permutation(4):
            law=laws[j] if j<3 else orth(r)
            v=[]
            for k in range(r.integers(8,17)):
                q=q@law
                v.append(block())
            visits.append((int(j),v))
    return initial,first,visits

def run(a):
    seed=a['seed']
    initial,first,visits=stream(seed,np.array(a['sensor']))
    model=Reuse(np.array(a['library']),np.array(a['best'][0][2]),initial,first)
    log=[];examples=[];early=[];late=[]
    for i,(j,v) in enumerate(visits):
        losses=[]
        for k,y in enumerate(v):
            p,w,d=model.block(y)
            err=((p-y)**2).reshape(11,8,8,8).mean((2,3))
            err=np.vstack([err,err[j if j<3 else 9]])
            losses.append(err.mean(1))
            log.append([i,j,k,*err.mean(1),*err[:,0],*w.mean((0,2))])
            if k in (0,1,len(v)-1):examples.append(dict(i=i,j=j,k=k,**d))
        early.append(np.mean(losses[1:3],0));late.append(np.mean(losses[-4:],0))
    fam=np.array([j<3 for j,v in visits])
    f=np.mean(np.array(early)[fam],0);b=np.mean(np.array(late)[~fam],0)
    checks=[f[8]<=.8*f[9],f[8]<=.8*f[10],f[8]<=1.5*f[11]+.02,b[8]<=1.10*b[9]+.01]
    return dict(seed=seed,withheld=a['order'][2],aligned=model.aligned,library=model.library,log=log,examples=examples,
                early=f,late=b,checks=checks,passes=all(checks),viable=f[11]<.4)
if __name__=='__main__':
    data=json.loads((here.parent/'441/results.json').read_text())
    out=[run(r) for r in data]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
