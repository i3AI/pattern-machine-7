from pathlib import Path
import sys,json,importlib,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r598.act import Controller
src=importlib.import_module('experiments.590.run')
N=17408
windows=[(2048,4096),(10240,12288),(12448,12466),(12466,12800),(13472,14496),(14496,14514),(14514,14848),(16384,N)]
def world(k):
    it=src.stream(k);R,(x,b,y),e,f,_,_=next(it)
    r=np.random.default_rng([598,k]);perm=r.permutation(4)
    P=np.stack([np.linalg.qr(r.normal(size=(12,8)))[0] for _ in range(4)])
    yield R,P,e,f
    for i in [0,512]:yield x[i:i+512,perm],b[i:i+512],x[i:i+512,0,:2],np.zeros((512,2)),np.zeros(512,int)
    for j,((x,b,y),g) in enumerate(it):
        t=1024+j*512+np.arange(512);c=(((t>=4256)&(t<12448))|(t>=14496)).astype(int)
        target=np.where(c.repeat(16)[:,None],y[:,:2],x[:,0,:2])
        yield x[:,perm],b,target,g[:,:2],c
def run(k):
    it=world(k);R,P,e,f=next(it);C=Controller(R,P,N)
    log=[];loss=[];samples={};chosen=[];route=[]
    for t,(x,b,z,g,ctx) in zip(range(0,N,512),it):
        C.start(t,x);m=len(x)//512
        for l in range(512):
            j,i=C.choose(t+l,g[l]);a=m*l+i
            C.teach(t+l,i,x[a],b[a]+e[t+l],z[a]+f[t+l,:2]);route.append(j);chosen.append(i)
        log.append(C.finish(t))
        if m==1:continue
        rows=np.arange(512);out=C.out;goal=g[:,None,None];truth=z.reshape(512,16,2)
        con=ctx if len(C.ready)==2 else np.zeros_like(ctx)
        p=np.stack([out[rows,route[-512:]],out[:,C.entry],out[:,2],out[rows,con]],1)
        dist=np.mean((truth-g[:,None])**2,2)
        ids=np.c_[((p-goal)**2).mean(3).argmin(2),np.zeros(512,int),dist.argmin(1)]
        assert np.array_equal(ids[:,0],chosen[-512:])
        reg=dist[rows[:,None],ids]-dist.min(1)[:,None]
        err=((p-truth[:,None])**2).mean((2,3))
        loss.extend(np.c_[reg,err])
        for w,(l,u) in enumerate(windows):
            s=max(t,l)-t;end=min(t+512,u)-t
            if s>=end:continue
            for q,h in enumerate([s,s+reg[s:end,0].argmax()]):
                if (w,q) in samples and (not q or samples[w,q]['regret'][0]>=reg[h,0]):continue
                samples[w,q]=dict(t=t+h,x=x[h*16:h*16+16],goal=g[h],preds=p[h],circuits=out[h],messages=C.h[h],actual=truth[h],choices=ids[h],regret=reg[h])
    loss=np.array(loss);cost=np.stack([loss[l-1024:u-1024].mean(0) for l,u in windows])
    return dict(seed=k,cost=cost,loss=loss.reshape(-1,16,10).mean(1),log=log,chosen=chosen,route=route,pred=C.pred,samples=[samples[i,j] for i in range(8) for j in range(2)],win=[cost[i,0]<cost[i,j] for i in [3,6] for j in [1,2]])
def estimate(rows):
    draws=np.random.default_rng([598,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,3,2]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

