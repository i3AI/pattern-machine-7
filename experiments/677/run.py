from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r677.unit import Ring
def filt(x,a):
    out=x*np.sqrt(a*(2-a))
    for i in range(1,len(x)):out[i]+=(1-a)*out[i-1]
    return out
def world(k):
    r=np.random.default_rng([677,k]);n=256+136*256
    a=np.exp(r.uniform(np.log(.03),np.log(.55),32))
    s=r.normal(size=(n,32,8));M=np.linalg.qr(r.normal(size=(32,8,8)))[0]
    state=filt(s[:,:,0],a);x=np.einsum('tni,nij->tnj',s,M)
    A=r.choice([-1,1],(n,32));noise=.3*r.normal(size=A.shape)
    return x,state,A,noise,a
def trial(k,N,data):
    x,s,A,noise,rate=data;x=x[:,:N];s=s[:,:N];A=A[:,:N]
    obs=noise[:,:N].copy()
    obs[2:]+=A[:-2]*s[:-2];obs[8:]+=A[:-8]*np.roll(s[:-8],-1,1)
    X=np.concatenate([x,filt(x,.25),filt(x,.03125)],2)
    u=Ring(k,N);r=np.random.default_rng([677,k,2])
    G=np.random.default_rng([677,k,3]).normal(size=(64,32,2))[:,:N].reshape(64,-1);G/=np.linalg.norm(G,axis=1,keepdims=True)
    H=[];cases=[];worst=-1
    for t in range(256):
        idx=256+t*136+np.arange(128);z=X[idx]
        target=A[idx,:,None]*np.stack([obs[idx+2],obs[idx+8]],2)
        truth=np.stack([s[idx],np.roll(s[idx],-1,1)],2)
        v,p=u.predict(z);h=np.zeros((3,6))
        h[1]=np.square(p-truth).mean((1,2,3));h[2]=np.square(target-p).mean((1,2,3))
        if t<192:u.learn(z,v,p,target,r.choice([-1,1],(128,32))[:,:N])
        else:
            true=truth.reshape(128,-1)@G.T
            act=np.where(p.reshape(6,128,-1)@G.T>=0,1,-1)
            loss=abs(true)[None]-act*true[None];h[0]=loss.mean((1,2))
            j,g=np.unravel_index(loss[0].argmax(),true.shape)
            if t==192 or loss[0,j,g]>worst:
                def sample(l,b):
                    return dict(t=t,j=int(l),g=int(b),goal=G[b].reshape(N,2),x=z[l],v=v[:,l],p=p[:,l],truth=truth[l],target=target[l],act=act[:,l,b],loss=loss[:,l,b])
                if t==192:cases.append(sample(0,0))
                elif len(cases)>1:cases.pop()
                cases.append(sample(j,g));worst=loss[0,j,g]
        H.append(h)
    H=np.stack(H);return dict(cases=cases,rate=rate[:N],sender=u.S[0]),H,H[192:].mean(0)
def run(k):
    data=world(k)
    cases,H,cost=zip(*(trial(k,w,data) for w in (4,32)))
    cost=np.vstack([*cost,cost[1][0]-cost[0][0]])
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1]),np.stack(H)
def stats(rows):
    idx=np.random.default_rng([677,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

