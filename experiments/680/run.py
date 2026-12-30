from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r680.unit import Net
def world(k,delayed):
    r=np.random.default_rng([680,k]);n=256+136*320
    s=r.normal(size=(n,8,8));M=np.linalg.qr(r.normal(size=(8,8,8)))[0]
    x=np.einsum('tni,nij->tnj',s,M)
    A=r.choice([-1,1],(n,8));obs=.3*r.normal(size=A.shape)
    h,l=(21,9) if delayed else (4,0)
    def window(v):
        pad=np.concatenate([np.zeros((h,)+v.shape[1:]),v]);cs=np.cumsum(pad,0)
        return (cs[h-l:h-l+n]-cs[:n])/np.sqrt(h-l)
    state=window(s[:,:,0]);X=window(x)
    right=np.roll(state,-1,1)
    obs[2:]+=A[:-2]*state[:-2];obs[8:]+=A[:-8]*right[:-8]
    return x,X,A,obs,np.stack([state,right],2)
def trial(k,delayed):
    x,X,A,obs,T=world(k,delayed);net=Net(k);net.issue(x[:256],X[:256])
    r=np.random.default_rng([680,k,2])
    G=np.random.default_rng([680,k,3]).normal(size=(64,16));G/=np.linalg.norm(G,axis=1,keepdims=True)
    cases=[];rates=[];H=[];worst=-1;base=[]
    for t in range(320):
        start=256+136*t;idx=start+np.arange(128);sl=slice(start,start+136)
        target=A[idx,:,None]*np.stack([obs[idx+2],obs[idx+8]],2);truth=T[idx]
        V=net.issue(x[sl],X[sl]);h,d,z,u,v,out,p=V;p=p[:128]
        rates.append(np.vstack([net.a,net.b]))
        score=truth.reshape(128,16)@G.T;act=np.where(p.reshape(128,6,16)@G.T>=0,1,-1)
        loss=abs(score[:,None])-act*score[:,None]
        H.append(np.stack([loss.mean((0,2)),((p-truth[:,None])**2).mean((0,2,3))]))
        if t<256:net.learn(V,target,r.choice([-1,1],(128,8,2)))
        else:
            base.append(abs(score).mean())
            j,g=np.unravel_index(loss[:,0].argmax(),(128,64))
            if t==256 or loss[j,0,g]>worst:
                def sample(i,b):
                    return dict(t=t,j=int(i),g=int(b),goal=G[b].reshape(8,2),x=x[idx[i]],hist=h[i],z=z[i],msg=out[i],p=p[i],truth=truth[i],target=target[i],act=act[i,:,b],loss=loss[i,:,b])
                if t==256:cases.append(sample(0,0))
                elif len(cases)>1:cases.pop()
                cases.append(sample(j,g));worst=loss[j,0,g]
    H=np.stack(H)
    return dict(cases=cases,baseline=np.mean(base),rates=rates),H,H[256:].mean(0)
def run(k):
    cases,H,cost=zip(*(trial(k,d) for d in [True,False]));cost=np.vstack(cost)
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,2]),np.stack(H)
def stats(rows):
    idx=np.random.default_rng([680,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

