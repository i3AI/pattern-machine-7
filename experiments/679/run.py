from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r679.unit import Population
def filt(x,a):
    out=x*np.sqrt(a*(2-a))
    for i in range(1,len(x)):out[i]+=(1-a)*out[i-1]
    return out
def world(k):
    r=np.random.default_rng([679,k]);n=256+136*384
    a=np.exp(r.uniform(np.log(.03),np.log(.55),24))
    s=r.normal(size=(n,24,8));M=np.linalg.qr(r.normal(size=(24,8,8)))[0]
    a=np.where(a<np.sqrt(.03*.55),.04,.45)
    rates=np.stack([a,.49-a])
    state=np.zeros((n,24))
    for i in range(n):
        h=rates[int(i>=256+192*136)]
        state[i]=(1-h)*state[i-1]+np.sqrt(h*(2-h))*s[i,:,0]
    x=np.einsum('tni,nij->tnj',s,M)
    A=r.choice([-1,1],(n,24));noise=.3*r.normal(size=A.shape)
    return x,state,A,noise,rates
def trial(k,N,data):
    x,s,A,noise,rate=data;x=x[:,:N];s=s[:,:N];A=A[:,:N]
    rng=np.random.default_rng([679,k,N,4]);perms=np.stack([rng.permutation(N) for _ in range(2)])
    P=np.broadcast_to(perms[0],(len(x),N))
    left=np.take_along_axis(s,P,axis=1);right=np.roll(left,-1,1)
    obs=noise[:,:N].copy();obs[2:]+=A[:-2]*left[:-2];obs[8:]+=A[:-8]*right[:-8]
    u=Population(k,N);r=np.random.default_rng([679,k,2])
    X=np.concatenate([x,filt(x,.25),filt(x,.03125)],2)
    G=np.random.default_rng([679,k,3]).normal(size=(64,24,2))[:,:N].reshape(64,-1);G/=np.linalg.norm(G,axis=1,keepdims=True)
    H=[];cases=[];base=[];learned=[]
    u.trace(x[:256],rate[0,:N])
    for t in range(384):
        idx=256+t*136+np.arange(128);alpha=rate[t//192,:N]
        hist,der=u.trace(x[idx[0]:idx[0]+136],alpha)
        z=np.zeros((128,7,N,24));z[:,:,:,:8]=hist[:128];z[:,3]=X[idx]
        learned.append(u.rate.copy())
        y=A[idx,:,None]*np.stack([obs[idx+2],obs[idx+8]],2)
        truth=np.stack([left[idx],right[idx]],2)
        req=P[idx[0]];T=np.eye(N,dtype=bool)[req];T|=np.roll(T,-1,0)
        V=u.issue(z,T);v,p,contact,probe=V
        true=truth.reshape(128,-1)@G.T
        act=np.where(p.reshape(7,128,-1)@G.T>=0,1,-1)
        loss=abs(true)[None]-act*true[None]
        err=abs(np.log(u.rate/alpha));err[3]=0
        wrong=(u.rate>np.sqrt(.04*.45))!=(alpha>np.sqrt(.04*.45));wrong[3]=False
        H.append(np.stack([loss.mean((1,2)),((p-truth)**2).mean((1,2,3)),1-(u.active*T).sum((1,2))/(2*N),err.mean(1),wrong.mean(1)]))
        base.append(abs(true).mean())
        if t%192>=160:
            j,g=np.unravel_index(loss[0].argmax(),true.shape)
            if t%192==160 or loss[0,j,g]>worst:
                def sample(l,b):
                    return dict(t=t,j=int(l),g=int(b),goal=G[b].reshape(N,2),x=z[l],sensor=x[idx[l]],v=v[:,l],p=p[:,l],truth=truth[l],target=y[l],act=act[:,l,b],loss=loss[:,l,b],active=u.active.copy(),req=req)
                if t%192==160:cases.append(sample(0,0))
                else:cases.pop()
                cases.append(sample(j,g));worst=loss[0,j,g]
        u.learn(z,V,y,r.choice([-1,1],(128,24))[:,:N],t,der[:128])
    H=np.stack(H);ends=[384,192,224,32]
    return dict(cases=cases,perms=perms,learned=np.array(learned),rate=rate[:,:N],baseline=[np.mean(base[e-32:e]) for e in ends]),H,np.vstack([H[e-32:e].mean(0) for e in ends])
def run(k):
    data=world(k)
    cases,H,cost=zip(*(trial(k,w,data) for w in (8,24)))
    cost=np.vstack(cost)
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1]),np.stack(H)
def stats(rows):
    idx=np.random.default_rng([679,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

