from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r592.revise import calibrate,revise,emit
src=importlib.import_module('experiments.591.run')
def setup(k,r):
    R,B,U,g,noise,Q=src.world(k)
    state=np.array(r['trajectory'][:3073]);x=state[:,:4].reshape(-1,2,2);y=state[:,4:]
    pick=np.r_[np.zeros(1024,int),np.array(r['choices'][:2048])[:,0]]
    u=U[np.arange(3072),pick]
    a=np.zeros((3072,2,2,12));a[:,:,:,0]=1;a[:,:,0,1:3]=x[:-1];a[:,:,0,3:5]=y[:-1,None];a[:,:,0,5:]=noise[:3072];a[:,:,1,1:3]=u
    z=np.zeros((3072,2,12));z[:,:,:2]=x[1:];z[:,:,2:4]=x[:-1];z[:,:,4:6]=y[:-1,None];z[:,:,6]=1
    d=np.random.default_rng([592,k]).normal(0,.25,(1024,2))
    for i in range(1,1024):d[i]=.96*d[i-1]+np.sqrt(1-.96**2)*d[i]
    return R,B,U,g,noise,Q,x,y,a,z,d
def run(k,r):
    R,B,U,g,noise,Q,X,Y,A,Z,d=setup(k,r)
    m=calibrate(A,Z,Y,Q);lo,hi=m[:2]
    x=np.tile(X[-1],(6,1,1));y=np.tile(Y[-1],(6,1))
    loss=[];tr=[];choices=[];samples={};late=np.zeros((6,4));past=[];rows=np.arange(6)
    for i in range(1024):
        t=3072+i;u=U[t]
        if i>=2:
            issued=past.pop(0)
            old=issued[:2]+past[0][2:5]+issued[5:]
            est,evidence,b=revise(m,x,y,old,late)
        elif i==1:
            est=past[0][0][:,0,:2].clip(-1,1);est[5]=x[5,0]
        else:est=x[:,0]
        belief=x.copy();belief[:,0]=est
        a=np.zeros((6,16,2,2,12));a[:,:,:,:,0]=1;a[:,:,:,0,1:3]=belief[:,None];a[:,:,:,0,3:5]=y[:,None,None];a[:,:,:,0,5:]=noise[t];a[:,:,:,1,1:3]=u
        h=np.stack([emit(a[:,:,j].reshape(-1,2,12),lo[j])[0] for j in (0,1)],1)
        q=emit(h,hi)[0].reshape(6,16,2);h=h.reshape(6,16,2,12)
        pred=h[:,:,:,:2].reshape(6,16,4)
        pick=np.mean((pred-g[t])**2,2).argmin(1)
        w=.73*np.einsum('bij,nbj->nbi',R,x)+.12*y[:,None];w[:,0]+=d[i]
        nx=np.tanh(w[:,None]+.65*np.einsum('bij,nbj->nbi',B,u)[None])
        ny=np.tanh(.7*y+.45*x.sum(1))
        err=np.mean((nx-g[t].reshape(2,2))**2,3)
        dist=err.mean(2)
        past.append((h[rows,pick],q[rows,pick],u[pick,0],y,noise[t,0],nx[rows,pick,1]))
        tr.append(np.c_[x.reshape(6,4),y,est]);choices.append(pick)
        if i>=2:
            loss.append(np.vstack([np.mean((x[:,0]-est)**2,1),err[rows,pick].T,dist[rows,pick]-dist.min(1)]))
            for j,v in enumerate([-i,loss[-1][1,0],loss[-1][0,3]-loss[-1][0,0]]):
                if j not in samples or v>samples[j]['value']:
                    samples[j]=dict(t=t,value=v,goal=g[t],menu=u.reshape(16,4),actual=nx.reshape(6,16,4),preds=pred,choices=pick,state=tr[-1],evidence=evidence,late=late,prior=old[0],forecast=old[1],previous=old[3],vis=old[5],revised=b,lastpush=old[2],noise=noise[t],pastnoise=old[4],loss=loss[-1])
            late=evidence
        x=nx[rows,pick];y=ny
    cost=np.mean(loss,0)
    return dict(seed=k,cost=cost,loss=loss,trajectory=tr,choices=choices,samples=list(samples.values()),win=[cost[1,0]<cost[1,j] for j in [1,3,4]])

def estimate(rows):
    draws=np.random.default_rng([592,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,5,4]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,r) for k,r in enumerate(json.loads((here.parent/"591"/"results.json").read_text()))]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

