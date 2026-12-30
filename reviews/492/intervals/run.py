from pathlib import Path
import numpy as np,json,sys,importlib.util
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
spec=importlib.util.spec_from_file_location('old',here.parent/'491/run.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from pm7.integrated.r491.frame import stats,fit,decide
from pm7.integrated.r492.local import *
U=old.U;I=np.arange(8)
names=['Local','Fixed','Ideal','Direct','Window','Fresh','Zero','StateFree']
times=[4095,4096,4160,4352,6143,6144,6208,7168]
def world(k):
    rng=np.random.default_rng([491,k])
    def orth(r):
        q,a=np.linalg.qr(r.normal(size=(8,8)));return q*np.sign(a.diagonal())
    M=orth(rng);T=np.stack([orth(rng) for _ in I])
    p=rng.permutation(8)
    while (p==I).any():p=rng.permutation(8)
    def explore(n,b):
        a=rng.integers(0,8,(n,b));u=np.eye(8)[a]*rng.choice([-1,1],(n,b,1))
        s=.3*rng.normal(size=(b,8));states=[s]
        for j in range(n):
            s=.68*s+.12*np.roll(s,1,1)+u[j]@M.T+.55*u[j].sum(1)[:,None]*np.einsum('bij,bj->bi',T[a[j]],s)+.08*rng.normal(size=s.shape)
            states.append(s)
        x=np.stack(states);mask=rng.random(x.shape).argsort(2).argsort(2)>=2
        return x,u,mask
    s,u,m=explore(7168,1);probe,_,mask=explore(24,256)
    goals=rng.integers(112,size=256);noise=.08*rng.normal(size=(256,8))
    L=np.tile(np.eye(8),(7169,1,1));L[4096:6144]=orth(np.random.default_rng([492,k]))
    obs=np.where(m[:,0],np.einsum('tij,tj->ti',L,s[:,0]),np.nan)
    q=probe[-1]
    truth=(.68*q+.12*np.roll(q,1,1))[:,None]+np.einsum('bji,ai->baj',M+.55*np.einsum('aji,bi->bja',T,q),U)
    return obs,u[:,0],L,M,q,mask[-1],truth,goals,noise
def run(k):
    v,u,L,M,q,mask,y,labels,noise=world(k)
    B=accumulate(v,u);fixed=B.copy();fixed[2048:]=B[2048]
    routes=[B,fixed,L@M]
    sets=[sample(v,u,b,j==2) for j,b in enumerate(routes)]
    idx=np.arange(256);goal=y[idx,labels]
    cost=((y+noise[:,None]-goal[:,None])**2).sum(2)
    random=cost.mean();oracle=cost[idx,labels].mean()
    rows=[]
    for i in times:
        mat=L[i];test=np.where(mask,q@mat.T,0);g=goal@mat.T
        def projected(j,d):
            a,b=sets[j];w=solve(a[:i,:d],b[:i]);R=routes[j][i]
            return decide(w,I,test@R,test,U)@R.T
        def direct(t):
            x=np.nan_to_num(v[t:i]);w=fit(stats(x,u[t:i],x,v[t+1:i+1]),81)
            return decide(w,I,test,test,U)
        phase=0 if i<4096 else 4096 if i<6144 else 6144
        pred=np.stack([projected(j,81) for j in range(3)]+[direct(0),direct(i-256),direct(phase),np.zeros_like(y),projected(0,17)])
        selected=((pred-g[None,:,None])**2).sum(3).argmin(2)
        achieved=cost[idx,selected];loss=achieved.mean(1)
        samples=[]
        for b in [0,1,2,int((achieved[0]-achieved[2]).argmax())]:
            act=selected[:,b]
            samples.append(dict(i=b,x=test[b],goal=g[b],chosen=act,forecast=pred[I,b,act],actual=(y[b,act]+noise[b])@mat.T,error=achieved[:,b],target=labels[b]))
        rows.append(dict(t=i,frame=B[i],agreement=(B[i]*(mat@M)).sum(1).mean(),loss=loss,score=100*(random-loss)/(random-oracle),accuracy=(selected==labels).mean(1),forecast=((pred-y@mat.T)**2).mean((1,2,3)),selected=selected,samples=samples))
    return dict(seed=k,rows=rows,random=random,oracle=oracle,transfer=bool(rows[3]['score'][0]>rows[3]['score'][4]),retention=bool(rows[-1]['score'][0]>=rows[0]['score'][0]-5))
def estimate(rows):
    z=np.array([[t['score'] for t in r['rows']] for r in rows])
    idx=np.random.default_rng([492,2]).integers(0,len(z),(50000,len(z)))
    def pack(d):
        lo,hi=np.percentile(d[idx].mean(1),[.025,.975],axis=0)
        return np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0)],-1)
    return dict(delta=pack(z[:,:,:1]-z),retained=pack(z[:,-1]-z[:,0]),opportunity=pack(z[:,:,2]-z[:,:,4]),mean=z.mean(0),commands=U)
if __name__=='__main__':
    rows=[run(k) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
