import importlib.util,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'043/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
P=m.P
def blank(j):
    n=4 if j==3 else 2
    return np.full((2*n**3,n),.5)
def indices(x,a,j):
    n=4 if j==3 else 2
    v=P[j,x]
    return ((a*n+np.roll(v,1))*n+v)*n+np.roll(v,-1)
def update(c,j,k,x,a,y):
    np.add.at(c,(indices(x,a,j),P[k,y]),1)
def forward(c,j,k,x,a):
    u=c[indices(x,a,j)]
    q=u/u.sum(1,keepdims=True)
    return q[:,P[k]]/(1 if k==3 else 2)
def choose(buffer):
    scores=[]
    for j in range(3):
        c=blank(j)
        for x,a,y in buffer:update(c,j,j,x,a,y)
        scores.append(sum(((forward(c,j,j,x,a)-np.eye(4)[y])**2).sum() for x,a,y in buffer))
    return int(np.argmin(scores))
def world(seed,change):
    rng=np.random.default_rng(seed)
    order=rng.permutation(3)
    z=rng.integers(2,size=32)
    side=rng.choice([-1,1])
    render=np.array([[np.flatnonzero(p==j) for j in range(2)] for p in P[:3]])
    x=render[order[0],z,rng.integers(2,size=32)]
    names=['carry','reset','fixed','raw','informed','restart']
    counts={n:blank(3 if n=='raw' else 0) for n in names}
    buffer=[]
    selected=0;fixed=0
    values={n:[] for n in names}
    demos=[]
    for step in range(384):
        a=int(rng.integers(2))
        j,k=order[step//128],order[min(2,(step+1)//128)]
        src=dict(carry=selected,reset=selected,fixed=fixed,raw=3,informed=j,restart=j)
        dest=dict(src,informed=k,restart=k)
        if j!=k:counts['restart']=blank(0)
        q={n:forward(counts[n],src[n],dest[n],x,a) for n in names}
        direction=-side if change and 127<=step<255 else side
        z=np.roll(z,direction)^(z&np.roll(z,-direction))^a
        y=render[k,z,rng.integers(2,size=32)]
        truth=(P[k][None,:]==z[:,None])*.5
        actual=np.eye(4)[y]
        assert np.all(P[k,y]==z)
        for n,p in q.items():
            values[n].append([((p-truth)**2).sum(1).mean()/2,((p-actual)**2).sum(1).mean()/2,float(src[n]==j)])
        if step in [0,63,126,127,128,129,130,131,134,191,254,255,256,257,258,259,262,383]:
            demos.append(dict(step=step,x=x.tolist(),y=y.tolist(),a=a,j=int(j),k=int(k),choice=selected,fixed=fixed,
                truth=truth[:4].tolist(),pred={n:p[:4].round(6).tolist() for n,p in q.items()}))
        buffer=(buffer+[(x,a,y)])[-2:]
        new=choose(buffer)
        if new!=selected:counts['reset']=blank(0)
        if step<64:fixed=new
        selected=new
        for n in names:
            if n in ['informed','restart']:update(counts[n],j,k,x,a,y)
            else:
                l=3 if n=='raw' else fixed if n=='fixed' else selected
                update(counts[n],l,l,x,a,y)
        x=y
    metrics={}
    for n,d in values.items():
        v=np.array(d)
        windows=[v[:8],v[63:127],v[127:135],v[191:255],v[255:263],v[320:384]]
        metrics[n]=dict(windows=[w.mean(0).tolist() for w in windows],early=np.concatenate(windows[2::2]).mean(0).tolist(),
            late=np.concatenate(windows[3::2]).mean(0).tolist(),trace=v[:,0].round(6).tolist())
    return dict(order=order.tolist(),metrics=metrics,examples=demos)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,stable=world(i,False),change=world(i,True)) for i in range(960,980)]))
