from pathlib import Path
import sys,json,copy,importlib.util
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous',here.parent/'488/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r490.channel import System,sign
seeds=prev.prev.seeds;widths=[8,64]
def evaluate(net,s,m):
    u=copy.deepcopy(net)
    slow,msg,last,fast,prior,post=[np.stack(a,1) for a in zip(*(u.block(np.where(m[:,i],s[:,i],np.nan)) for i in range(512)))]
    y=sign(s);truth=y.mean(2)
    l=np.where(m[:,:,0,None],0,(slow-truth[:,:,None])**2).sum(-1)/2
    b=np.where(m[:,:,:,None],0,(fast-y[:,:,:,None])**2).sum(-1).mean(2)/2
    rows=[]
    for j in range(16):
        a=l[j].reshape(4,128,5);worst=int((l[j,:,0]-l[j,:,1]).argmax())
        examples=[dict(i=i,truth=s[j,i],mask=m[j,i,0],prior=prior[j,i],post=post[j,i],history=last[j,i],msg=msg[j,i],fast=fast[j,i],slow=slow[j,i],target=truth[j,i]) for i in [0,15,127,128,255,256,271,383,384,399,511,worst]]
        rows.append(dict(samples=examples,loss=l[j],fast_loss=b[j],visits=a.mean(1),early=a[2:,:16].mean(1),fast=b[j].reshape(4,128,2).mean(1),bits=(msg[j]>0).reshape(4,128,4,8).mean(1)))
    return rows
def run(w):
    s,m=prev.inputs();net=System(seeds,w);out=[]
    for i in range(8192):
        net.block(np.where(m[:,i],s[:,i],np.nan))
        if 4*(i+1) in prev.ages:
            out.append(evaluate(net,s[:,8192:],m[:,8192:]))
            print(w,4*(i+1),flush=True)
    return list(zip(*out))
def stats(rows):
    idx=np.random.default_rng([490,2]).integers(0,16,(50000,16));out={}
    def summary(x):
        lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        return np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0)],-1)
    for key in ['visits','early','fast']:
        a=np.array([[[q[key] for q in pair] for pair in r['scores']] for r in rows])
        if key!='early':a=(a[:,:,:,:2]+a[:,:,:,2:])/2
        g=100*(1-a[...,:1]/a[...,1:])
        g=np.concatenate([g,g.mean(3,keepdims=True)],3)
        out[key]=dict(error=a.mean(0),effect=summary(g),change=summary(g[:,1]-g[:,0]))
    return out
if __name__=='__main__':
    results=[run(w) for w in widths]
    rows=[dict(seed=k,scores=[q[j] for q in results]) for j,k in enumerate(seeds)]
    for r in rows:
        def gain(a):
            v=a['visits'];m=(v[:2]+v[2:])/2
            return (1-m[:,0]/m[:,1]).mean()
        a,b=[gain(v[1]) for v in r['scores']]
        r.update(wider=bool(b>a),positive=bool(b>0))
    for name,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda x:x.tolist(),allow_nan=False))
