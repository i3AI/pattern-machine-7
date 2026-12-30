from pathlib import Path
import json,sys,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r568.two import Second
from pm7.integrated.r566.relay import Relay
world=importlib.import_module('experiments.566.run').world
def setup(k,n,separate):
    x,d,f,i,s,u,v,_=world(k,n,0)
    rot=world(k,n,1)[1];m=n//2
    if separate:
        rng=np.random.default_rng([566,k,n])
        z=rng.normal(size=x.shape);rng.normal(size=(32,32))
        y=z[:,8:16].copy()
        for l,r in enumerate([.11,.23,.39,.62]):
            a=8*r
            y[:,2*l:2*l+2]=y[:,2*l:2*l+2]@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        rot=y@np.linalg.qr(rng.normal(size=(8,8)))[0]
    true=np.c_[d,rot];L=12*n
    rng=np.random.default_rng([568,k,n])
    noise=rng.normal(0,.2,(24,8))
    A=rng.choice(n,24,replace=False);B=rng.choice([-1,1],24)
    goals=rng.normal(size=(5*m//12,2,8))
    goals=np.repeat(4*goals/np.linalg.norm(goals,axis=-1,keepdims=True),12,0).reshape(-1,16)
    eps=u-s[:,None]*x[i]
    ids=np.r_[i[:L],A,i[:8]];sg=np.r_[s[:L],B,s[:8]]
    return x,true,f,ids,sg,eps,v,noise,goals
def train(k,n,j):
    x,y,f,i,s,eps,v,noise,q=setup(k,n,j)
    r=Relay(len(x),f);L=n*12;state=np.zeros(16);pairs=[]
    for t in range(L+33):
        if t>=8:state=.9*state+s[t-8]*y[i[t-8]]
        if t<=L:
            r.tick(t,s[t-1]*x[i[t-1]]+eps[t-1] if t else None,v[t-8] if t>=8 else None)
            if t<L:r.press(t,i[t],s[t],s[t]*x[i[t]])
            else:
                r.refresh();second=Second(r.B[0],f,len(x))
        else:
            r.a[i[t-1]]+=1;r.A[i[t-1]]+=x[i[t-1]]+s[t-1]*eps[t-1]
        if L<=t<L+24:pairs.append(s[t]*r.A[i[t]]/(r.a[i[t]]+1.1))
        if L+8<=t<L+32:
            l=t-8
            second.observe(pairs[l-L],i[l],s[l],s[l]*y[i[l],8:]+noise[l-L])
    return second,r.A,r.a,state,x,y,(i[-7:]+1)*s[-7:],eps[L+32:],q
def play(data,n,j):
    second,A,a,state,x,y,queue,eps,q=data
    A=A.copy();a=a.copy();m=n//2
    actions=list(queue);states=[state];samples=[];new=np.arange(n,len(x))
    for t,g in enumerate(q):
        z=A/(a+1.1);p=second.predict(j,z,y)
        if t==0:old=p[:n,:8].copy()
        if t==3*m:
            assert np.array_equal(old,p[:n,:8])
            mse=((p[n:,8:]-y[n:,8:])**2).mean()
        menu=new if t<3*m else np.arange(n)
        width=16 if t<3*m else 8
        l=np.array(actions[-7:])
        base=.9**8*state+((.9**np.arange(7,0,-1))*np.sign(l))@p[abs(l)-1]
        U=p[menu,:width]
        dot=U@(g-base)[:width]
        b=((U*U).sum(1)-2*abs(dot)).argmin()
        i=menu[b];s=1 if dot[b]>=0 else -1
        if t in (0,m,3*m-1,3*m):
            samples.append(dict(t=t,state=state,goal=g[:width],pending=l,early=z[i],fixed=z[i]@second.proj[2],press=s*(i+1),pulse=s*p[i],correct=s*y[i],out=base+s*p[i]))
        actions.append(s*(i+1));A[i]+=x[i]+s*eps[t];a[i]+=1
        state=.9*state+np.sign(l[0])*y[abs(l[0])-1];states.append(state)
    for l in actions[-7:]:
        state=.9*state+np.sign(l)*y[abs(l)-1];states.append(state)
    goal=np.array(states[8:])
    for e in samples:e['truth']=goal[e['t']]
    loss=((goal-q)**2).reshape(-1,2,8).mean(-1)
    u,v=loss[:3*m].mean(0)
    return dict(actions=actions[7:],loss=loss,cost=[u,v,(u+v)/2,loss[3*m:,0].mean(),mse],samples=samples)
def run(k,n,j):
    d=train(k,n,j);paths=[play(d,n,l) for l in range(6)]
    c=np.array([p['cost'] for p in paths]).T
    return dict(seed=k,n=n,separate=j,paths=paths,cost=c,win=[c[2,0]<c[2,h] for h in (1,2,4)])

def estimate(rows):
    draws=np.random.default_rng([568,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,4,5]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,n,j) for j in [0,1] for n in [48,192] for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

