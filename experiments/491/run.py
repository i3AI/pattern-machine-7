from pathlib import Path
import numpy as np,json,sys,itertools
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r491.frame import *
I=np.arange(8)
U=np.array([(a*np.eye(8)[i]+b*np.eye(8)[j])/np.sqrt(2) for i,j in itertools.combinations(I,2) for a,b in itertools.product([-1,1],repeat=2)])
names=['Frame','Exact','Direct','Fresh','History','MeanEffect','Blind']
schedule=[[4095],[0,64,256,2047],[0,64,1024]]
def world(k):
    rng=np.random.default_rng([491,k])
    def orth():
        q,r=np.linalg.qr(rng.normal(size=(8,8)))
        return q*np.sign(r.diagonal())
    M=orth();T=np.stack([orth() for _ in I])
    p=rng.permutation(8)
    while (p==I).any():p=rng.permutation(8)
    def explore(n,b):
        a=rng.integers(0,8,(n,b))
        u=np.eye(8)[a]*rng.choice([-1,1],(n,b,1))
        s=.3*rng.normal(size=(b,8));states=[s]
        for j in range(n):
            s=.68*s+.12*np.roll(s,1,1)+u[j]@M.T+.55*u[j].sum(1)[:,None]*np.einsum('bij,bj->bi',T[a[j]],s)+.08*rng.normal(size=s.shape)
            states.append(s)
        x=np.stack(states);mask=rng.random(x.shape).argsort(2).argsort(2)>=2
        return x,u,mask
    s,u,m=explore(7168,1);x=np.where(m,s,np.nan)[:,0]
    phases=[]
    for l,r,layout in [(0,4095,I),(4096,6143,p),(6144,7168,I)]:
        z=x[l:r+1,layout];v=np.nan_to_num(z)
        phases.append((v[:-1],u[l:r,0],np.vstack([np.zeros((1,8)),v[:-2]]),z[1:]))
    probe,_,visible=explore(24,256);current=probe[-1]
    query=np.where(visible[-2:],probe[-2:],0.)
    effects=M+ .55*np.einsum('aji,bi->bja',T,current)
    truth=(.68*current+.12*np.roll(current,1,1))[:,None]+np.einsum('bji,ai->baj',effects,U)
    target=rng.integers(len(U),size=256);noise=.08*rng.normal(size=(256,8))
    return phases,p,query,truth,target,noise,(M,T,current)
def run(k):
    phases,p,query,truth,target,noise,_=world(k)
    rows=[];idx=np.arange(256)
    goal=truth[idx,target]
    cost=((truth+noise[:,None]-goal[:,None])**2).sum(2)
    random=cost.mean();oracle=cost[idx,target].mean()
    empty=stats(*(a[:0] for a in phases[0]))
    base=[empty]*3
    for phase,(data,times,layout) in enumerate(zip(phases,schedule,[I,p,I])):
        old,x=query[:,:,layout];g=goal[:,layout];y=truth[:,:,layout]
        if phase:old0=old.copy()
        for t in times:
            cur=stats(*(a[:t] for a in data));responses=fingerprint(cur)
            if phase==0:ref=responses
            maps=[assign(ref,responses) if phase else I,np.argsort(layout),I]
            combined=[combine(a,transport(cur,b)) for a,b in zip(base,maps)]
            answers=[]
            for j,d in enumerate([81,81,81,81,89,17,9]):
                route=[0,1,2,2,2,0,2][j]
                w=fit(cur if j==3 else combined[route],d)
                answers.append(decide(w,maps[route],x,old,U))
            pred=np.array(answers)
            selected=((pred-g[None,:,None])**2).sum(-1).argmin(-1)
            achieved=cost[idx,selected];loss=achieved.mean(1)
            samples=[]
            for i in (0,1,2,int((achieved[0]-achieved[1]).argmax())):
                act=selected[:,i]
                samples.append(dict(i=i,x=x[i],old=old[i],goal=g[i],chosen=act,forecast=pred[np.arange(7),i,act],actual=y[i,act]+noise[i,layout],expected=y[i,act],error=achieved[:,i],target=target[i]))
            rows.append(dict(phase=phase,t=t,layout=layout,alignment=maps[0],response=responses,correct=(layout[maps[0]]==I).mean(),loss=loss,score=100*(random-loss)/(random-oracle),accuracy=(selected==target).mean(1),forecast=((pred-y)**2).mean((1,2,3)),selected=selected,samples=samples))
        base=combined
    return dict(seed=k,rows=rows,random=random,oracle=oracle,goals=target,transfer=bool(rows[2]['score'][0]>rows[2]['score'][3]),retention=bool(rows[-1]['score'][0]>=rows[0]['score'][0]-5))
def estimate(rows):
    z=np.array([[t['score'] for t in r['rows']] for r in rows])
    idx=np.random.default_rng([491,2]).integers(0,len(z),(50000,len(z)))
    def pack(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975],axis=0)
        return np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0)],-1)
    return dict(delta=pack(z[:,:,:1]-z),retained=pack(z[:,-1]-z[:,0]),opportunity=pack(z[:,:,1]-z[:,:,3]),mean=z.mean(0),commands=U)
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
