from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r593.teach import learn,emit
prev=importlib.import_module('experiments.592.run')
def world(k,r):
    R,B,U,g,noise,Q,X,Y,A,Z,_=prev.setup(k,r)
    lo,hi,w,s,D=prev.calibrate(A,Z,Y,Q)
    B[0]=np.array([[0,-1],[1,0]])@B[0]
    rng=np.random.default_rng([593,k])
    probes=rng.uniform(-.8,.8,(512,10));u=rng.normal(size=(512,16,2,2))
    u*=2/np.linalg.norm(u,axis=(2,3),keepdims=True)
    return R,B,U,g,noise,Q,X,Y,A,Z,lo,D,probes,u,rng.normal(0,.25,(512,2,7))
def run(k,r):
    R,B,U,g,noise,Q,X,Y,A,Z,lo,D,probes,u,pnoise=world(k,r)
    x=np.zeros((2049,2,2));y=np.zeros((2049,2));x[0]=X[-1];y[0]=Y[-1]
    choices=[];estimated=[x[0,0]];est=x[0,0]
    for i in range(2048):
        t=i+3072
        if i>0:
            if i>1:estimated.append((np.r_[y[i],y[i-1],x[i-1,1],1.]@D).clip(-1,1))
            a,_=prev.src.inputs(np.stack([estimated[-1],x[i-1,1]]),y[i-1],U[t-1,choices[-1]:choices[-1]+1],noise[t-1])
            est=emit(a[:,0],lo[0])[0][0,:2].clip(-1,1)
        a,_=prev.src.inputs(np.stack([est,x[i,1]]),y[i],U[t],noise[t])
        p=np.hstack([emit(a[:,j],lo[j])[0][:,:2] for j in (0,1)])
        j=np.mean((p-g[t])**2,1).argmin();choices.append(j)
        x[i+1]=np.tanh(.73*np.einsum('bij,bj->bi',R,x[i])+.65*np.einsum('bij,bj->bi',B,U[t,j])+.12*y[i])
        y[i+1]=np.tanh(.7*y[i]+.45*x[i].sum(0))
    estimated.append((np.r_[y[-1],y[-2],x[-2,1],1.]@D).clip(-1,1))
    estimated=np.array(estimated)
    ts=np.arange(3072,5119)
    models,vis,L=learn(A,Z,Q,estimated,x,y,U[ts,choices[:-1]],noise[ts])
    a=np.zeros((512,16,2,2,12));a[:,:,:,:,0]=1
    xx=probes[:,:4].reshape(-1,2,2);yy=probes[:,4:6];goal=probes[:,6:]
    a[:,:,:,0,1:3]=xx[:,None];a[:,:,:,0,3:5]=yy[:,None,None];a[:,:,:,0,5:]=pnoise[:,None];a[:,:,:,1,1:3]=u
    a=a.reshape(-1,2,2,12)
    v=emit(a[:,1],vis)[0][:,:2]
    pred=[np.c_[emit(a[:,0],m)[0][:,:2],v] for m in models]
    V=np.c_[np.ones(8192),probes[:,:6].repeat(16,axis=0),u.reshape(-1,4)]
    target=np.tanh(.73*np.einsum('bij,nbj->nbi',R,xx)[:,None]+.65*np.einsum('bij,nkbj->nkbi',B,u)+.12*yy[:,None,None]).reshape(512,16,4)
    pred.insert(3,V@L);pred.append(target.reshape(-1,4))
    out=np.stack(pred,1).reshape(512,16,6,4).transpose(0,2,1,3)
    pick=((out-goal[:,None,None])**2).mean(3).argmin(2)
    err=((out-target[:,None])**2).reshape(512,6,16,2,2).mean((2,4))
    dist=((target-goal[:,None])**2).mean(2);hidden=((target[:,:,:2]-goal[:,None,:2])**2).mean(2)
    reg=dist[np.arange(512)[:,None],pick]-dist.min(1)[:,None]
    loss=np.stack([err[:,:,0],reg,err[:,:,1],hidden[np.arange(512)[:,None],pick]],1)
    cost=loss.mean(0)
    samples=[dict(t=i,menu=u[i].reshape(16,4),goal=goal[i],dims=4,actual=target[i],preds=out[i],choices=pick[i],regret=reg[i],state=probes[i,:6],noise=pnoise[i]) for i in (0,reg[:,0].argmax())]
    return dict(seed=k,cost=cost,loss=loss,actions=choices,states=np.c_[x.reshape(-1,4),y],estimated=estimated,samples=samples,choices=pick,win=[cost[1,0]<cost[1,j] for j in [1,2,3]])
def estimate(rows):
    draws=np.random.default_rng([593,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,4,3]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,r) for k,r in enumerate(json.loads((here.parent/"591"/"results.json").read_text()))]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

