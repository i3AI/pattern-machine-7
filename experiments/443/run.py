from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s439',here.parent/'439/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r443.combine import Learned
from pm7.integrated.r438.response import states
from pm7.integrated.r434.network import inputs
def world(r,n,reverse,t):
    a,b=prev.orth(r),prev.orth(r)
    y=r.normal(size=(n*64+1,8));y[1:]*=np.sqrt(.19)
    truth=[]
    for k in range(n):
        truth.append(.9*t.T@a@t)
        for j in range(k*64,k*64+64):y[j+1]+=.9*(y[j]@a)
        u,_,vt=np.linalg.svd(b@a if reverse else a@b)
        a,b=b,u@vt
        assert np.max(np.abs(b.T@b-np.eye(8)))<1e-12
    z=y@t
    x=inputs(z[0],z[1:]).reshape(n,64,9);out=z[1:].reshape(n,64,8)
    s,c=map(np.stack,zip(*(states(h,v) for h,v in zip(x,out))))
    return x[:,:,1:],out,s,c,np.stack(truth)
def run(seed):
    r=np.random.default_rng([seed,443]);rev=bool(seed%2)
    first=world(r,192,rev,np.eye(8))
    model=Learned(first[2][:128],first[3][:128])
    logs=[];examples=[]
    for j,(x,y,s,c,truth) in enumerate(([v[126:] for v in first],world(r,128,rev,prev.orth(r)))):
        pred,ids=model.predict(s,c)
        known=(s[1:-1]@s[:-2] if rev else s[:-2]@s[1:-1])/.9
        maps=np.concatenate([pred,known[None],np.zeros_like(known[None])])
        p=x[2:]@maps
        logs.append(np.stack([((p-y[2:])**2).mean((2,3)),((maps-truth[2:])**2).mean((2,3))],2).transpose(1,0,2))
        for i in (0,1,len(ids)-1):
            examples.append(dict(split=j,i=i,x=x[i+2,0],s=s[i:i+2],c=c[i:i+2],maps=maps[:,i],out=p[:,i,0],target=y[i+2,0],nearest=ids[i],truth=truth[i+2]))
    score=logs[1][:,:,0].mean(0)
    checks=[score[0]<=1.25*score[7]+.02,*[score[0]<=.75*score[k] for k in (1,2,6,3,8)]]
    return dict(seed=seed,reverse=rev,weights=model.weights,logs=logs,examples=examples,checks=checks,passes=all(checks),gain=score[0]<=.9*score[5],viable=score[7]<.5)
if __name__=='__main__':
    out=[run(seed) for seed in range(43200,43220)]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
