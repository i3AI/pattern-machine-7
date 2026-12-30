from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r672.system import make,choose
def world(k,w):
    r=np.random.default_rng([672,k,w]);n=576*4
    rate=r.uniform(.02,.15,w);rate[:3]=[.04,.06,.04]
    f=r.integers(0,2,(n,w-2));f[1:,8:12]=f[:-1,:1]^(r.random((n-1,4))<.1)
    order=r.permutation(12);bank=.25+2.*f[:,order]
    flips=r.random((576*264,w))<rate;flips[0]=r.random(w)<.5
    s=(1.-2*(np.cumsum(flips,0,dtype=np.uint8)%2)).reshape(576,264,w)
    s[:,:,2:]*=.5+f.reshape(576,4,-1)[:,np.minimum(np.arange(264)//64,3)]
    x=s@np.linalg.qr(r.normal(size=(w,w)))[0]+.06*r.normal(size=s.shape)
    b=np.random.default_rng([672,k,w,2]);U=np.linalg.qr(b.normal(size=(6,4)))[0]
    F=f[:,:4]*2.-1;D=(F[:,1:]*[1,.65,.45])@U[:,:3].T
    A=b.choice([-1,1],n);O=A[:,None]*D+F[:,:1]*U[:,3]+.25*b.normal(size=D.shape)
    return x,s[:,:,:2].copy(),bank.reshape(-1,4,12),order,A.reshape(-1,4),O.reshape(-1,4,6),D.reshape(-1,4,6),F[:,1:].reshape(-1,4,3)
def trial(k,w):
    X,C,B,order,A,O,D,F=world(k,w)
    rank=choose(B[:256],A[:256],O[:256]);picks=[*rank.argmax(1),np.random.default_rng([672,k,w,1]).integers(12),rank[0].argmax(),int(np.where(order==1)[0][0])]
    nets,heads,raw,true=make(k,w,picks)
    H=np.zeros((64,7,8));cases=[];test=[]
    for t,(x,c,y) in enumerate(zip(X,C,B)):
        target=np.column_stack([c[h:h+256,j] for j in (0,1) for h in (2,8)])
        out={u:u.predict(x,t) for u in heads}
        ar=np.c_[(x[:256].reshape(4,64,w)[:,:32]**2).mean(1),np.ones(4)];at=np.c_[F[t],np.ones(4)]
        if t<512:
            if t>=384:
                for l,a in [(heads[u],v[0][2]) for u,v in out.items()]+[(raw,ar),(true,at)]:
                    l.update(a,np.sign(O[t]*A[t,:,None]-a@l.w))
            for u,v in out.items():u.update(t,x,v[0],target,y[:,picks[nets.index(u)],None],None)
            continue
        if t==512:
            G=np.random.default_rng([672,k,w,3]).normal(size=(64,6));G/=np.linalg.norm(G,axis=1,keepdims=True)
        P=np.stack([out[u][0][2]@heads[u].w for u in nets]+[ar@raw.w,at@true.w,np.zeros((4,6))],1)
        act=np.where(P@G.T>=0,1,-1);reward=D[t]@G.T
        loss=np.abs(reward[:,None])-act*reward[:,None]
        test.append(loss);h=H[t-512];h[0]=loss.mean((0,2));h[1]=((P-D[t,:,None])**2).mean((0,2))
        for i,u in enumerate(nets):
            v,now,p,L=out[u]
            for j in (0,1):h[2+2*j:4+2*j,i]=((p[:,j]-target)**2).reshape(256,2,2).mean((0,2))
            h[6,i]=((v[3][:,0]-y[:,picks[i]])**2).mean()
        h[2:6,7]=1
        j,l=np.unravel_index(loss[:,0].argmax(),(4,64))
        if t==512 or loss[j,0,l]>best:
            def sample(i,g):
                b=i*64+31;io=[]
                for u in nets:
                    v,now,p,L=out[u]
                    io.append(dict(z=v[0][b],a=v[2][i],slow=v[3][i,0],fast=p[b],now=now[b],latent=[L[0][b],L[3][b]],truth=x[[b+2,b+8]]@u.net.sender.w))
                return dict(t=t,i=int(i),g=int(g),goal=G[g],x=x[b],future=x[[b+2,b+8]],current=c[b],target=target[b],bank=y[i],io=io,ar=ar[i],at=at[i],P=P[i],D=D[t,i],act=act[i,:,g],loss=loss[i,:,g])
            if t==512:cases.append(sample(0,0))
            elif len(cases)==2:cases.pop()
            cases.append(sample(j,l));best=loss[j,0,l]
    return dict(cases=cases,picks=picks,order=order,rank=rank,bygoal=np.mean(test,(0,1))),H,H.mean(0)
def run(k):
    cases,H,cost=zip(*(trial(k,w) for w in (24,64)));cost=np.vstack(cost)
    return dict(k=k,cost=cost,data=cases,win=cost[:,0]<cost[:,3]),np.stack(H)
def stats(rows):
    idx=np.random.default_rng([672,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

