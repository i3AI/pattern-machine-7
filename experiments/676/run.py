from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r676.unit import build
def avg(x,r):
    y=x*r
    for t in range(1,len(x)):y[t]+=(1-r)*y[t-1]
    return y
def world(k,w):
    r=np.random.default_rng([676,k,w]);n=512*264+512
    s=r.normal(size=(n,w))
    s[:,2:]=avg(s[:,2:],.25)*np.sqrt(1-.75**2)/.25
    x=s@np.linalg.qr(r.normal(size=(w,w)))[0]
    def rms(h):return np.sqrt(h/(2-h)*(1+.75*(1-h))/(1-.75*(1-h)))
    X=np.column_stack([x,avg(x,.25)/rms(.25),avg(x,.03125)/rms(.03125)])
    F=np.stack([avg(s[:,i],h)*np.sqrt((2-h)/h) for i,h in enumerate([.4,.05])],1)
    U=np.linalg.qr(r.normal(size=(3,2)))[0]
    D=(F[:,:,None]*U.T).reshape(n,6)
    held=(F[:,0]>0)&(F[:,1]<0)
    a=r.choice([-1,1],n);a[held&(np.arange(n)<512+384*264)]=0
    O=.3*r.normal(size=(n,3))
    for i,h in enumerate((2,8)):O[h:]+=a[:-h,None]*D[:-h,3*i:3*i+3]
    idx=np.arange(512)[:,None]*264+512+np.arange(256)
    y=np.concatenate([x[idx+2,0,None],x[idx+8,1,None],a[idx,None]*O[idx+2],a[idx,None]*O[idx+8]],2)
    return X[idx],y,D[idx],held[idx],a[idx]
def run(k):
    data,H,cost=zip(*(trial(k,w) for w in (12,48)));cost=np.vstack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,2]),np.stack(H)
def trial(k,w):
    X,Y,D,B,A=world(k,w);nets=build(k,w);r=np.random.default_rng([676,k,w,2])
    G=np.random.default_rng([676,k,w,3]).normal(size=(64,6));G/=np.linalg.norm(G,axis=1,keepdims=True)
    H=[];cases=[];worst=-1;tot=np.zeros((3,7));count=0
    for t,(x,y,d,b,action) in enumerate(zip(X,Y,D,B,A)):
        sign=r.choice([-1,1],(256,4));perm=r.permutation(256)
        V=[u.issue(x,sign) for u in nets];p=np.stack([v[2] for v in V],1)
        fast=((p[:,:,:2]-y[:,None,:2])**2).mean((0,2))
        e=((p[:,:,2:]-d[:,None])**2).mean(2)
        h=np.zeros((5,7));h[0]=fast;h[1]=e.mean(0)
        if t>=384:
            score=d@G.T;pick=np.where(p[:,:,2:]@G.T>=0,1,-1)
            loss=np.abs(score[:,None])-score[:,None]*pick
            h[2]=loss.mean((0,2))
            h[3]=loss[b].mean(2).sum(0);h[4]=e[b].sum(0)
            count+=b.sum();tot[0]+=h[3];tot[1]+=h[4];tot[2]+=abs(score[b]).mean(1).sum()
            if b.any():
                rows=np.where(b)[0]
                l,g=np.unravel_index(loss[b,0].argmax(),(len(rows),64));j=rows[l]
                def sample(i,g):
                    return dict(t=t,j=int(i),g=int(g),x=x[i],y=y[i],D=d[i],action=int(action[i]),goal=G[g],z=[v[1][i] for v in V],p=p[i],pick=pick[i,:,g],loss=loss[i,:,g])
                if not cases:cases.append(sample(rows[0],0))
                if loss[j,0,g]>worst:
                    cases[1:]=[sample(j,g)];worst=loss[j,0,g]
        else:
            mask=np.ones_like(y);mask[:,2:]=((action!=0)&(t>=64))[:,None]
            for u,v in zip(nets,V):u.learn(v,y,mask,sign,perm)
        H.append(h)
    H=np.stack(H)
    cost=np.vstack([tot[:2]/count,H[384:,2].mean(0),H[384:,1].mean(0),H[48:64,0].mean(0),H[352:384,0].mean(0),H[384:,0].mean(0)])
    return dict(cases=cases,count=int(count),constant=tot[2,0]/count,zero=np.mean(Y[352:384,:,:2]**2),S=nets[0].S,R=nets[0].R),H,cost
def stats(rows):
    idx=np.random.default_rng([676,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

