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
from pm7.integrated.r735.unit import Policy,bias
from copy import deepcopy
def prior(k):
    net,u,m,slots,log=practice(k)
    idx,rot,b,state,st,(x,g),_=setup(k)
    a=Policy(len(net.slots));named=Reader(6,len(net.slots))
    ps,_=codes(net,x);acts=[]
    for t,c in enumerate((idx+k)%2):
        z=feat(x[t],u[c])@m@rot[c]
        y=move(state,z,b);p=[v[t] for v in ps];s=np.tile(state,(8,1))
        o,_=a.issue(p,s,1);named.issue(None,p,None,s,(c,slots[c]))
        j=int((o@g[t]).argmax());state=y[j];acts.append(j)
        a.learn(j,state);named.learn(j,state)
    return net,u,m,slots,rot,b,state,a,named,acts
def generate(k):
    r=np.random.default_rng([735,k]);q=np.random.default_rng([735,k,1])
    alpha=.5+.45*np.sin(r.uniform(0,2*np.pi)+np.arange(512)*2*np.pi/128)
    def menus(r):
        x=r.normal(size=(512,8,12));g=r.normal(size=(512,6))
        return x,g/np.linalg.norm(g,axis=1,keepdims=True)
    return alpha,q.normal(size=(512,6)),menus(r),menus(q)
from pm7.integrated.r736.unit import Trace
def kernels(k):
    r=np.random.default_rng([736,k])
    a=np.linalg.qr(r.normal(size=(8,3)))[0];b=np.linalg.qr(r.normal(size=(6,3)))[0]
    delays=np.array([r.integers(lo,hi+1) for lo,hi in [(3,8),(10,18),(20,28)]])
    return r,a,b,delays
def effect(x,u):return np.concatenate([feat(x,i) for i in u[:2]],-1)
def history(k):
    net,u,m,_,rot,b,state,agent,_,actions=prior(k)
    x=setup(k)[5][0];xs=[x[np.arange(len(x)),actions]]
    alpha,_,(xx,gg),_=generate(k)
    ps,_=codes(net,xx);more=[]
    for t,h in enumerate(alpha):
        pred,_=agent.issue([z[t] for z in ps],np.tile(state,(8,1)),0)
        j=int((pred@gg[t]).argmax());more.append(j)
        state=sum(q*move(state,feat(xx[t,j],u[i])@m@rot[i],b) for i,q in enumerate([h,1-h]))
        agent.learn(j,state)
    xs.append(xx[np.arange(len(xx)),more])
    x=np.vstack(xs);p=np.hstack(codes(net,x)[0])
    r,a,b,delays=kernels(k);inputs=effect(x,u)@a
    gauges=[];s=np.zeros(3)
    for t in range(len(x)):
        s*=np.array([.7,.82,.9])
        for i,d in enumerate(delays):
            if t>=d:s[i]+=inputs[t-d,i]
        gauges.append(s@b.T+.25*r.normal(size=6))
    return net,u,x,p,np.array(gauges),np.r_[actions,more],agent,state,s,inputs,rot,m,setup(k)[2],alpha
from pm7.integrated.r738.unit import Learn
def stream(k):
    r=np.random.default_rng([738,k]);other=np.linalg.qr(r.normal(size=(8,3)))[0]
    g=r.normal(size=(65,6));g/=np.linalg.norm(g,axis=1,keepdims=True)
    return other,np.repeat(g,96,axis=0),r.normal(size=(6144,8,12)),r.random(6144)<.25,r.integers(8,size=6144),.25*r.normal(size=(6144,6))
def probe(r,paths,net,u,a,kernel,change):
    x=r.normal(size=(512,8,12));c=r.integers(4,40,size=512);w=r.uniform(2,8,512)
    g=r.normal(size=(512,6));g/=np.linalg.norm(g,axis=1,keepdims=True)
    t=np.exp(-.5*((np.arange(40)-c[:,None])/w[:,None])**2);t/=t.sum(1,keepdims=True)
    f=(t[:,:,None]*g[:,None]).reshape(512,-1)
    target=np.einsum('naj,nj->na',effect(x,u)@a,f@kernel.T)
    z=np.concatenate(codes(net,x)[0],-1)
    reg=[]
    for q in paths:
        q.update_fit()
        b=q.tmp if q.select(change if q.j==4 else False) else q.old
        pred=np.einsum('naj,nj->na',z,f@b.T) if q.j!=5 else np.zeros_like(target)
        reg.append(target.max(1)-target[np.arange(512),pred.argmax(1)])
    return np.stack(reg,1)
def run(k):
    net,u,old,p,y,actions,ag,state,s,inputs,rot,m,b,alpha=history(k)
    base=Trace(k)
    for z in zip(old,p,y):base.update(*z)
    paths=[Learn(j,base.pub) for j in range(6)]
    _,a,B,d=kernels(k);decay=np.array([.7,.82,.9])
    lag=np.arange(40)[:,None]-d;kernel=(((lag>=0)*decay**lag.clip(0)).T[:,:,None]*B.T[:,None,:]).reshape(3,-1)
    other,g,x,coin,opt,noise=stream(k);rng=np.random.default_rng([738,k,1])
    ps=np.concatenate(codes(net,x)[0],-1)
    s=np.tile(s,(6,1));feed=np.zeros((6184,6,3));feed[:40]=inputs[-40:,None]
    scores=[];trace=[];cases=[];tests=[];worst=-1;first=None
    for t in range(6144):
        change=1536<=t<4608
        mat=other if change else a;weight=g[t:t+40]/40
        pulse=effect(x[t],u)@mat
        val=pulse@(kernel@weight.ravel());val-=val.mean()
        pick,pred,use=map(np.stack,zip(*(q.issue(t,ps[t],weight,coin[t],opt[t],change if q.j==4 else False) for q in paths)))
        trace.append([pick,use])
        feed[t+40]=pulse[pick]
        s=s*decay+np.stack([feed[t+40-delay,:,j] for j,delay in enumerate(d)],1)
        obs=s@B.T+noise[t]
        loss=val.max()-val[pick]
        scores.append(loss)
        def ex():return dict(t=t,x=x[t],g=g[t],p=pred,y=val,pick=pick,loss=loss,use=use,coin=bool(coin[t]),obs=obs)
        if first is None and not coin[t]:first=ex()
        if loss[0]>worst:worst=loss[0];bad=ex()
        for q,z in zip(paths,obs):q.learn(z)
        if t+1 in [1536,4608,6144]:
            cases.append([first,bad]);first=None;worst=-1
            tests.append(probe(rng,paths,net,u,mat,kernel,change))
    trace=np.stack(trace);scores=np.array(scores)
    np.save(here/f'log{k}.npy',trace);np.save(here/f'test{k}.npy',np.stack(tests))
    cost=[];usage=[]
    for j,t in enumerate([1536,4608,6144]):
        cost.extend([scores[t-768:t].mean(0),tests[j].mean(0)])
        usage.append(trace[t-768:t,1].mean(0))
    cost=np.stack(cost)
    return dict(k=k,data=cases,usage=usage,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([738,1]).integers(0,12,(50000,12))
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
