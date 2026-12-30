import numpy as np
from pm7.integrated.r851.unit import update
from pm7.integrated.r856.unit import live

def risk(p,y,k,clock):
    r=np.random.default_rng([857,k,clock])
    label=r.random(p.shape).argsort(1)<3
    tie=r.random(p.shape).argsort(1)
    u=r.uniform(0,.25,p.shape)
    var=r.choice([.01,.16],len(y))
    noise=r.normal(size=y.shape)*np.sqrt(var[:,None])
    err=(p-y)**2
    w=np.zeros((12,49));t=np.zeros((2,12));last=np.zeros(12)
    recent=np.full(12,.125);constant=.125
    g=np.eye(2)*.01;b=np.array([0.,.00125])
    rows=[]
    for i,(f,v,e) in enumerate(zip(p,label,err)):
        mag=f*(1-f)
        q=np.concatenate([t.ravel(),[1.],last,mag-.125])
        pred=np.clip(.125+w@q,.0001,1)
        a=np.stack([mag,np.ones(12)],1)
        cal=np.clip(a@np.linalg.solve(g,b),.0001,1)
        rows.append(np.stack([pred,mag,recent,cal,np.full(12,constant),u[i]]))
        g=.97*g+a[v].T@a[v];b=.97*b+a[v].T@e[v]
        recent+=.1*(e-recent)*v;constant+=.1*(e[v].mean()-constant)
        update(w,q,(e-pred)*v)
        last=pred-.125;t[0]=t[1];t[1]=np.where(v,e-.125,0)
    R=np.stack(rows)
    rank=np.lexsort((np.broadcast_to(tie[:,None],R.shape),-R),axis=2)
    chosen=rank.argsort(2)<3
    inspect=np.where(chosen,y[:,None],p[:,None])
    noisy=y+noise
    fuse=p[:,None]+R/(R+var[:,None,None])*(noisy-p)[:,None]
    return dict(risk=R,inspect=inspect,fuse=fuse,noise=noise,var=var,chosen=chosen,label=label,tie=tie,w=w,t=t,last=last,g=g,b=b,recent=recent,constant=constant)

