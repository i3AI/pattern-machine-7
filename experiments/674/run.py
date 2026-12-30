from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r672.system import choose
from pm7.integrated.r670.system import System
from pm7.integrated.r673.system import Fusion
from pm7.integrated.r674.system import Belief
def world(k,w):
    r=np.random.default_rng([674,k,w]);n=576*4
    rate=r.uniform(.02,.15,w);rate[:3]=[.04,.06,.04]
    f=r.integers(0,2,(n,w-2));f[1:,8:12]=f[:-1,:1]^(r.random((n-1,4))<.1)
    f[1:,1:4]=(f[0,1:4]+np.cumsum(r.random((n-1,3))<.08,0))%2
    order=r.permutation(12);bank=.25+2.*f[:,order]
    flips=r.random((576*264,w))<rate;flips[0]=r.random(w)<.5
    s=(1.-2*(np.cumsum(flips,0,dtype=np.uint8)%2)).reshape(576,264,w)
    s[:,:,2:]*=.5+f.reshape(576,4,-1)[:,np.minimum(np.arange(264)//64,3)]
    x=s@np.linalg.qr(r.normal(size=(w,w)))[0]+.06*r.normal(size=s.shape)
    b=np.random.default_rng([674,k,w,2]);U=np.linalg.qr(b.normal(size=(6,4)))[0]
    F=f[:,:4]*2.-1;D=(F[:,1:]*[1,.65,.45])@U[:,:3].T
    A=b.choice([-1,1],n);O=A[:,None]*D+F[:,:1]*U[:,3]+.25*b.normal(size=D.shape)
    return x,s[:,:,:2].copy(),bank.reshape(-1,4,12),order,A.reshape(-1,4),O.reshape(-1,4,6),D.reshape(-1,4,6),F[:,1:].reshape(-1,4,3)
def trial(k,w):
    X,C,B,order,A,O,D,F=world(k,w)
    rank=choose(B[:256],A[:256],O[:256]);pick=int(rank[0].argmax())
    masks=np.random.default_rng([674,k,w,4]).random((576,2))<.5
    masks=np.stack([masks,~masks],2).reshape(-1,4)
    net=System(k+500,w);fusion=Fusion();state=Belief();H=[];cases=[];fast=[];traces=[]
    for t,(x,c,y,mask) in enumerate(zip(X,C,B,masks)):
        target=np.column_stack([c[h:h+256,j] for j in (0,1) for h in (2,8)])
        a,now,p,L=net.predict(x,t)
        v=fusion.predict(a[0],a[2],mask)
        bins=state.read((v[0]@net.net.slow.w).ravel(),a[3].ravel())
        label=(y[:,pick]>1.25).astype(int)
        if t<512:
            if t>=384:state.learn(bins,mask,label,A[t,:,None]*O[t])
            if t>=384:fusion.learn(v,A[t,:,None]*O[t],mask,t,D[t] if t>=448 else None)
            net.update(t,x,a,target,y[:,pick,None],None)
            continue
        if t==512:
            G=np.random.default_rng([674,k,w,3]).normal(size=(64,6));G/=np.linalg.norm(G,axis=1,keepdims=True)
        prob,bp=state.predict(bins,mask);P=np.concatenate([bp,fusion.combine(v,mask)[:,[1,0,6]]],1)
        act=np.where(P@G.T>=0,1,-1);reward=D[t]@G.T
        loss=np.abs(reward[:,None])-act*reward[:,None]
        H.append(np.stack([loss.mean(2),((P-D[t,:,None])**2).mean(2),np.c_[(prob-label[:,None])**2,np.zeros((4,3))]],1))
        fast.append(((p[:,:2]-target[:,None])**2).reshape(256,2,2,2).mean((0,3)))
        traces.append(prob)
        j,l=np.unravel_index(loss[:,0].argmax(),(4,64))
        if t==512 or loss[j,0,l]>best:
            def sample(i,g):
                b=i*64+31
                io=dict(z=a[0][b],a=a[2][i],slow=a[3][i,0],fast=p[b],now=now[b],latent=[L[0][b],L[3][b]],truth=x[[b+2,b+8]]@net.net.sender.w)
                return dict(t=t,i=int(i),g=int(g),goal=G[g],x=x[b],future=x[[b+2,b+8]],current=c[b],target=target[b],bank=y[i],io=io,bins=bins[i],prob=prob[i],direct=v[2][i],prior=v[3][i],ar=v[0][i],at=v[1][i],P=P[i],D=D[t,i],act=act[i,:,g],loss=loss[i,:,g],full=bool(mask[i]))
            if t==512:cases.append(sample(0,0))
            elif len(cases)==2:cases.pop()
            cases.append(sample(j,l));best=loss[j,0,l]
    H=np.vstack(H);full=masks[512:].ravel();change=np.diff(F[511:,:,0].ravel())[-256:]!=0
    subsets=[np.ones(256,bool),~full,full,change,~change,full&change,(~full)&change]
    count=[s.sum() for s in subsets];assert min(count)>0,count
    return dict(cases=cases,pick=pick,order=order,hist=state.bins,total=state.total,means=state.effect/(state.total[:,None]-1),weights=fusion.weights(),err=fusion.err/64,count=count,fast=np.mean(fast,0),trace=np.vstack(traces)),H,np.vstack([H[s].mean(0) for s in subsets])
def run(k):
    cases,H,cost=zip(*(trial(k,w) for w in (24,64)));cost=np.vstack(cost)
    return dict(k=k,cost=cost,data=cases,win=cost[:,0]<cost[:,1]),np.stack(H)
def stats(rows):
    idx=np.random.default_rng([674,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

