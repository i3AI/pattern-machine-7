import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r727.unit import Unit
def feat(x,u):return (abs(x@u)-np.sqrt(2/np.pi))/np.sqrt(1-2/np.pi)
from pm7.integrated.r728.unit import Memory
from pm7.integrated.r729.unit import Recognizer
def world(k):
    r=np.random.default_rng([728,k]);b=np.linalg.qr(r.normal(size=(12,12)))[0]
    u=[b[:,:4],b[:,4:8],np.roll(b[:,4:8],1,axis=1)]
    m=np.linalg.qr(r.normal(size=(6,4)))[0].T
    w=[np.vstack([r.normal(size=(12,8))/np.sqrt(12),np.zeros(8)]) for _ in range(3)]
    h=[np.vstack([r.normal(size=(8,6))/np.sqrt(8),np.zeros(6)]) for _ in range(3)]
    lengths=np.r_[r.integers(224,272,3),r.integers(48,80,3)]
    lengths[-1]+=(-sum(lengths))%8
    visits=np.repeat(np.arange(6),lengths);ids=np.array([0,1,2,1,0,2])[visits]
    q=np.random.default_rng([728,k,1]);x=q.normal(size=(len(ids),8,12));g=q.normal(size=(len(ids),6))
    return r,u,m,w,h,visits,ids,x,g/np.linalg.norm(g,axis=1,keepdims=True)
def draw(r,u,m,ids):
    x=r.normal(size=(8,16,16,12))
    y=np.stack([feat(a,u[i])@m for a,i in zip(x,ids)])+.15*r.normal(size=(8,16,16,6))
    return x,np.take_along_axis(y,r.random(y.shape[:3]).argsort(2)[...,None],axis=2)
def masks(v):
    early=np.zeros(len(v),bool)
    for j in range(3,6):early[np.flatnonzero(v==j)[:16]]=True
    return [v==j for j in range(6)]+[early,(v>=3)&~early]
def run(k):
    r,u,m,w,h,v,ids,x,g=world(k)
    mem=[Recognizer(w,h,t) for t in ['trace','live','broken']]+[Memory(w,h,t) for t in ['error','one']]
    named=[];fresh=None;pred=[];used=[];assigned=[]
    for t in range(0,len(v),8):
        sl=slice(t,t+8)
        a,b,c,d,e=[z.issue(x[sl]) for z in mem]
        used.extend([[z.active if z.slots else -1 for z in mem]]*8)
        selected=[]
        for j in range(8):
            i=ids[t+j]
            if i==len(named):named.append(Unit(w[i],h[i],named))
            if t+j==0 or v[t+j]!=v[t+j-1]:fresh=Unit(w[i],h[i],[])
            def issue(model):return model.issue(x[t+j:t+j+1])[0][0,0]
            pred.append([a[j,:,0],b[j,:,0],c[j,:,0],d[j,:,0],e[j,:,0],issue(named[i]),a[j,:,1]])
            selected.append((fresh,named[i]))
        raw,y=draw(r,u,m,ids[sl])
        for j,models in enumerate(selected):
            for z in models:z.learn(raw[j],y[j])
        assigned.extend([[z.train(raw,y) for z in mem]]*8)
    p=np.array(pred);truth=np.stack([feat(a,u[i])@m for a,i in zip(x,ids)])
    pick=(p*g[:,None,None]).sum(3).argmax(2)
    val=(truth*g[:,None]).sum(2)
    reg=val.max(1)[:,None]-np.take_along_axis(val,pick,1)
    err=((p-truth[:,None])**2).mean((2,3))
    def ex(j):return dict(t=int(j),x=x[j],g=g[j],p=p[j],y=truth[j],pick=pick[j],loss=reg[j],used=used[j],assigned=assigned[j])
    data=[];cost=[];scores=np.zeros((2,1104,7));scores[:,:len(v)]=np.stack([reg,err])
    for mask in masks(v):
        jj=np.flatnonzero(mask);data.append([ex(jj[0]),ex(jj[reg[mask,0].argmax()])])
        cost.extend([reg[mask].mean(0),err[mask].mean(0)])
    cost=np.array(cost)
    return dict(k=k,data=data,visits=v,used=used,assigned=assigned,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([729,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
