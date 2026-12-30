from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r591.steer import train,predict,inputs
N=8192
def world(k):
    r=np.random.default_rng([591,k]);a=r.uniform(-.35,.35,2)
    R=np.array([[[np.cos(i),-np.sin(i)],[np.sin(i),np.cos(i)]] for i in a])
    B=np.array([np.linalg.qr(r.normal(size=(2,2)))[0] for _ in range(2)])
    u=r.normal(size=(N,16,2,2));u*=2/np.linalg.norm(u,axis=(2,3),keepdims=True)
    return R,B,u,r.uniform(-.8,.8,(N//8,4)).repeat(8,0),r.normal(0,.25,(N,2,7)),np.array([[np.linalg.qr(r.normal(size=(12,8)))[0] for j in (0,1)] for i in range(3)])
windows=[(1024,3072),(3072,5120),(5120,7168),(7168,N)]
def run(k):
    R,B,U,g,noise,Q=world(k)
    A=np.zeros((N,2,2,12));V=np.zeros((N,11));Z=np.zeros((N,2,12));H=Z.copy();Y=np.zeros((N,2))
    x=np.zeros((2,2));y=np.zeros(2);choices=[];loss=[];samples={};trace=[]
    for t,u in enumerate(U):
        a,v=inputs(x,y,u,noise[t])
        nx=np.tanh(.73*np.einsum('bij,bj->bi',R,x)+.65*np.einsum('bij,nbj->nbi',B,u)+.12*y)
        ny=np.tanh(.7*y+.45*x.sum(0));future=np.tanh(.7*ny+.45*nx.sum(1))
        z=np.zeros((16,2,12));z[:,:,:2]=nx;z[:,:,2:4]=x;z[:,:,4:6]=y;z[:,:,6]=1
        if t<1024:j=0
        else:
            if t%512==0:model=train(t,A,V,Z,H,Y,Q)
            joint=3072<=t<7168
            p,h=predict(model,a,v,z,x,y,joint)
            truth=future if joint else nx.reshape(16,4)
            p=np.concatenate([p,truth[None]])
            goal=g[t,:truth.shape[1]]
            ids=np.mean((p-goal)**2,2).argmin(1);j=ids[0]
            dist=np.mean((truth-goal)**2,1);reg=dist[ids]-dist.min()
            loss.append([reg,dist[ids],np.mean((truth-p)**2,(1,2))])
            choices.append(ids);H[t]=h[j]
            w=next(i for i,(s,b) in enumerate(windows) if s<=t<b)
            for f in (0,1):
                if (w,f) not in samples or (f and reg[0]>samples[w,f]['regret'][0]):
                    samples[w,f]=dict(t=t,menu=u.reshape(16,4),goal=goal,dims=len(goal),actual=truth,preds=p,choices=ids,regret=reg,x=x,y=y,early=h,target=z,noise=noise[t])
        trace.append(np.r_[x.ravel(),y]);A[t]=a[j];V[t]=v[j];Z[t]=z[j];Y[t]=future[j]
        x=nx[j];y=ny
    loss=np.array(loss)
    cost=np.vstack([loss[a-1024:b-1024].mean(0) for a,b in windows])
    return dict(seed=k,cost=cost,loss=loss,trajectory=trace,choices=choices,samples=[samples[i,j] for i in range(4) for j in range(2)],win=[cost[6,0]<cost[6,j] for j in [1,2,3]])
def estimate(rows):
    draws=np.random.default_rng([591,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,4,2]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

