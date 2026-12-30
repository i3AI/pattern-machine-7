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
from pm7.integrated.r734.unit import Reader,codes
def practice(k):
    _,u,m,w,h,v,ids,_,_=world(k)
    ag=Agent(w,h,0);r=np.random.default_rng([730,k]);slots=[];log=[]
    for t in range(0,len(v),8):
        x,g,noise,perm,_=offers(r)
        p=ag.predict(x);a=(p*g[:,:,None]).sum(-1).argmax(2)
        raw=x[np.arange(8)[:,None],np.arange(256),a]
        y=np.stack([feat(b,u[i])@m for b,i in zip(raw,ids[t:t+8])])+noise
        z=np.take_along_axis(y.reshape(8,16,16,6),perm[...,None],axis=2)
        slots.extend([ag.train(raw.reshape(8,16,16,12),z)]*8);log.append(a)
    return ag,u,m,[int(np.bincount(np.array(slots)[v==j]).argmax()) for j in range(2)],np.vstack(log)
def setup(k):
    r=np.random.default_rng([734,k]);q=np.random.default_rng([734,k,1])
    lengths=r.integers(192,256,4)
    def orth(n):return np.linalg.qr(r.normal(size=(6,n)))[0]
    rotations=[orth(6),orth(6)];motor=orth(3)
    idx=np.repeat(np.arange(4),lengths);n=len(idx)
    def draws(a):
        x=a.normal(size=(n,8,12));g=a.normal(size=(n,6))
        return x,g/np.linalg.norm(g,axis=1,keepdims=True)
    return idx,rotations,motor,r.normal(size=6),q.normal(size=(n,6)),draws(r),draws(q)
def move(state,cmd,b):
    p=state[...,:3];v=state[...,3:]
    for j in range(4):
        v=.84*v-.18*p
        if j==0:v=v+.5*np.tanh(cmd@b)
        p=p+v
    return np.concatenate([p,v],-1)
def masks(idx):
    t=np.arange(len(idx))-np.searchsorted(idx,idx)
    return [(idx<2)&(t<32),(idx<2)&(t>=32),(idx>=2)&(t<32),(idx>=2)&(t>=32)]
def run(k):
    net,u,m,slots,log=practice(k)
    np.save(here/f'practice{k}.npy',log.astype(np.uint8))
    idx,rot,b,s0,st,(x,g),(xx,gg)=setup(k)
    n=len(idx);state=np.tile(s0,(7,1))
    agents=[Reader(j,len(net.slots)) for j in range(7)]
    loss=[];records=[];actions=[]
    X=np.concatenate([x,xx],1)
    ps,hs=codes(net,X)
    for t,c in enumerate((idx+k)%2):
        z=feat(X[t],u[c])@m@rot[c]
        y=move(state[:,None],z[None,:8],b);yy=move(st[t],z[8:],b)
        p=np.stack([a.issue(X[t],[v[t] for v in ps],[v[t] for v in hs],np.repeat(np.stack([state[j],st[t]]),8,axis=0),(c,slots[c]) if j==6 else None) for j,a in enumerate(agents)])
        val=y@g[t];pv=yy@gg[t]
        pick=(p[:,:8]@g[t]).argmax(1);test=(p[:,8:]@gg[t]).argmax(1)
        reg=val.max(1)-val[np.arange(7),pick]
        loss.append([reg,pv.max()-pv[test],((p[:,8:]-yy)**2).mean((1,2))])
        actions.append([pick,test,[a.pick for a in agents]])
        records.append(dict(t=t,x=x[t],g=g[t],state=state,p=p[:,:8],y=y,pick=pick,loss=reg,reader=[a.pick for a in agents],old=[v[t,:8] for v in ps],probe=dict(x=xx[t],g=gg[t],state=st[t],p=p[:,8:],y=yy,pick=test)))
        state=y[np.arange(7),pick]
        for a,j,v in zip(agents,pick,state):a.learn(j,v)
    loss=np.array(loss);scores=np.zeros((1024,3,7));scores[:n]=loss
    np.save(here/f'acts{k}.npy',np.array(actions,dtype=np.uint8))
    data=[];cost=[]
    for mask in masks(idx):
        t=np.flatnonzero(mask);data.append([records[t[0]],records[t[loss[t,0,0].argmax()]]]);cost.extend(loss[t].mean(0))
    cost=np.array(cost)
    return dict(k=k,slots=slots,data=data,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([734,1]).integers(0,12,(50000,12))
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
