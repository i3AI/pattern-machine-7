from pathlib import Path
import json,sys,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r570.clock import Clock,choose
world=importlib.import_module('experiments.566.run').world
def setup(k,n,j):
    x,y,f,i,s,u,_,_=world(k,n,j)
    m=n//2;L=n*12
    lag=(3,6,10,12)[k%4]
    g=np.random.default_rng([567,k,n]).normal(size=(5*m//12,8))
    q=np.repeat(4*g/np.linalg.norm(g,axis=1,keepdims=True),12,0)
    noise=np.random.default_rng([570,k,n]).normal(0,.2,(L+5*m,8))
    eps=u-s[:,None]*x[i]
    return x,y,(i[:L]+1)*s[:L],lag,q,noise,eps
def run(k,n,j):
    x,y,buttons,lag,q,noise,eps=setup(k,n,j)
    m=n//2;L=12*n
    A=np.zeros_like(x);cnt=np.full((len(x),1),1.1)
    clock=Clock(n)
    z=np.zeros((12,32));w=np.zeros(8)
    for t in range(L+1):
        if t>=lag:
            a=buttons[t-lag]
            w=.9*w+np.sign(a)*y[abs(a)-1]
        measured=w+noise[t]
        if t>=12:
            idx=buttons[t-12:t][::-1]
            d=measured-.9*last
            fore=clock.read(z,abs(idx)-1,np.sign(idx),d)
        last=measured
        if t<L:
            b=abs(buttons[t])-1;s=np.sign(buttons[t])
            z[1:]=z[:-1].copy();z[0]=s*A[b]/cnt[b]
            A[b]+=x[b]+s*eps[t];cnt[b]+=1
    W=np.linalg.solve(clock.G,clock.H)
    lags=[*list(clock.loss.argmin(1)+1),lag,8,0]
    paths=[]
    for l in lags:
        B=A.copy();c=cnt.copy();state=w;history=list(buttons[-12:]);traj=[state];samples=[]
        M=W[l-1] if l else W[0]*0
        mse=np.mean((A[:n]/cnt[:n]@M-y[:n])**2)
        for h,goal in enumerate(q):
            menu=np.arange(n,n+m) if h<3*m else np.arange(n)
            p=B/c@M
            level=state+noise[L+h]
            a,base=choose(level,goal,history,p,l,menu) if l else (0,level)
            b=abs(a)-1;s=np.sign(a)
            if h in (0,m//2,3*m-1,3*m):
                samples.append(dict(h=h,goal=goal,level=level,history=history[-12:],action=a,early=s*B[b]/c[b],pulse=s*p[b],actual=s*y[b],out=base+s*p[b]))
            history.append(a)
            if a:
                B[b]+=x[b]+s*eps[L+h];c[b]+=1
            u=history[-lag]
            state=.9*state+np.sign(u)*y[abs(u)-1];traj.append(state)
        for u in history[-lag+1:]:
            state=.9*state+np.sign(u)*y[abs(u)-1];traj.append(state)
        true=np.array(traj[lag:])
        for e in samples:e['truth']=true[e['h']]
        err=((true-q)**2).mean(1)
        paths.append(dict(actions=history[12:],samples=samples,loss=err,cost=[mse,err[:3*m].mean(),err[3*m:].mean(),err[:m//2].mean()]))
    c=np.array([p['cost'] for p in paths]).T
    return dict(seed=k,n=n,family=j,lag=lag,lags=lags,paths=paths,cost=c,loss=clock.loss,last=dict(fore=fore,target=d,buttons=idx),win=[c[1,h]<c[1,3] for h in (0,1,2)])

def estimate(rows):
    draws=np.random.default_rng([570,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,2,3]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,n,j) for j in [0,1] for n in [48,192] for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

