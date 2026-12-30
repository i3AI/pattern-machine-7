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
from pm7.integrated.r730.unit import Agent,forecast
def offers(r):
    a=r.normal(size=(8,256,4,12));g=r.normal(size=(8,256,6));g/=np.linalg.norm(g,axis=-1,keepdims=True)
    return a,g,.15*r.normal(size=(8,256,6)),r.random((8,16,16)).argsort(2),r.integers(4,size=(8,256))
def masks(v):
    early=np.zeros(len(v),bool)
    for j in range(3,6):early[np.flatnonzero(v==j)[:16]]=True
    return [v==j for j in range(6)]+[early,(v>=3)&~early]
def run(k):
    _,u,m,w,h,v,ids,x,g=world(k);r=np.random.default_rng([730,k])
    mem=[Agent(w,h,t) for t in range(4)]
    named=[];used=[];assigned=[];pred=[];acts=[];loss=[];examples=[]
    for t in range(0,len(v),8):
        sl=slice(t,t+8)
        a,goal,noise,perm,rand=offers(r)
        used.extend([[z.active if z.slots else -1 for z in mem]]*8)
        for i in ids[sl]:
            if i==len(named):named.append(Unit(w[i],h[i],named))
        def known(q):return np.stack([forecast(named[i],b) for b,i in zip(q,ids[sl])])
        pred.append(np.stack([*[z.predict(x[sl]) for z in mem],known(x[sl]),np.zeros((8,8,6))],1))
        f=[z.predict(a) if j!=1 else np.zeros((8,256,4,6)) for j,z in enumerate(mem)]
        f.extend([known(a),np.zeros_like(f[1])])
        choices=np.stack([(z*goal[:,:,None]).sum(-1).argmax(2) for z in f],2);choices[:,:,1]=rand
        acts.append(choices)
        truth=np.stack([feat(b,u[i])@m for b,i in zip(a,ids[sl])])
        val=(truth*goal[:,:,None]).sum(-1)
        loss.append((val.max(2,keepdims=True)-np.take_along_axis(val,choices,2)).mean(1))
        for l in range(8):
            examples.append(dict(x=a[l,0],g=goal[l,0],y=truth[l,0],p=[z[l,0] for z in f],pick=choices[l,0]))
        selected=[]
        for j in range(5):
            ix=np.arange(8)[:,None],np.arange(256),choices[:,:,j]
            raw=a[ix].reshape(8,16,16,12)
            y=(truth[ix]+noise).reshape(8,16,16,6)
            y=np.take_along_axis(y,perm[...,None],axis=2)
            if j<4:selected.append(mem[j].train(raw,y))
            else:
                for i,b,c in zip(ids[sl],raw,y):named[i].learn(b,c)
        assigned.extend([selected]*8)
    p=np.concatenate(pred);real=np.vstack(loss);truth=np.stack([feat(a,u[i])@m for a,i in zip(x,ids)])
    pick=(p*g[:,None,None]).sum(3).argmax(2)
    val=(truth*g[:,None]).sum(2)
    reg=val.max(1)[:,None]-np.take_along_axis(val,pick,1)
    err=((p-truth[:,None])**2).mean((2,3))
    def ex(j):return dict(t=int(j),x=x[j],g=g[j],p=p[j],y=truth[j],pick=pick[j],loss=reg[j],used=used[j],assigned=assigned[j],actual=examples[j])
    data=[];cost=[];scores=np.zeros((3,1104,6));scores[:,:len(v)]=np.stack([real,reg,err])
    for mask in masks(v):
        jj=np.flatnonzero(mask);data.append([ex(jj[0]),ex(jj[reg[mask,0].argmax()])])
        cost.extend([a[mask].mean(0) for a in (real,reg,err)])
    cost=np.array(cost)
    decisions=np.zeros((1104,256,6),np.uint8);decisions[:len(v)]=np.vstack(acts)
    np.save(here/f'choices{k}.npy',decisions)
    return dict(k=k,data=data,visits=v,used=used,assigned=assigned,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([730,1]).integers(0,12,(50000,12))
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
