from pathlib import Path
import numpy as np,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.router_v1 import Router,Bank

def generate(seed):
    g=np.random.default_rng(seed)
    n=32768
    c=np.zeros(n,int)
    t=0;j=0
    while t<n:
        end=t+g.integers(1024,3073)
        c[t:end]=j
        j=1-j;t=end
    sign=1-2*c
    cues=g.choice([-1,1],(2,n,2))
    z=g.normal(size=(2,n,8))
    for t in range(1,n):
        prev=z[:,t-1,:2]
        z[:,t,:2]=.97*sign[t]*prev[:,::-1]*[-1,1]+np.sqrt(1-.97**2)*z[:,t,:2]
    z[:,:,2:4]=.12*cues
    z[:,:,4:]*=np.linspace(.4,1.1,4)
    x=z@np.linalg.qr(g.normal(size=(2,8,8)))[0]
    effects=cues.prod(0)*sign[:,None]
    a=g.choice([-1,1],n)
    lag=g.permutation([5,13])
    gauge=g.choice([-1,1],(n,2)).astype(float)
    for k,h in enumerate(lag):
        gauge[h:,k]=effects[:-h,k]*a[:-h]
        assert np.array_equal(gauge[h:,k]*a[:-h],effects[:-h,k])
    gauge+=g.normal(0,.1,gauge.shape)
    goals=g.normal(size=(n,2))
    return x,a,gauge,goals/np.linalg.norm(goals,axis=1,keepdims=True),effects,c,lag

def rescore(router,history):
    r=[]
    for F,P,ld in router.models:
        y=history[:,:,1:]-history[:,:,:-1]@F[:,None]
        r.append(((y@P[:,None])*y).sum((0,2,3))/4+ld)
    return np.array(r).T

def process(x,a,gauge,seed,context):
    u=np.linalg.qr(np.random.default_rng([seed,330]).normal(size=(2,8,6)))[0]
    banks=[Bank(u) for _ in range(5)]
    seq,static=Router(True),Router(False)
    n=len(a)
    output=[]
    for t in range(0,n,64):
        obs=x[:,t:t+64]
        first=seq.choose(obs,t)
        second=static.choose(obs,t)
        direction=np.zeros(64,int)
        swapped=np.full(64,-1)
        if t>=512:
            if t==512:
                cross=x[:,:511].transpose(0,2,1)@x[:,1:512]
                skew=cross-cross.transpose(0,2,1)
                assert np.allclose(skew,-skew.transpose(0,2,1))
            past=np.lib.stride_tricks.sliding_window_view(x[:,t-4:t+64],5,axis=1).transpose(0,1,3,2)
            direction=(((past[:,:,:-1]@skew[:,None])*past[:,:,1:]).sum((0,2,3))<0).astype(int)
            if len(seq.models)==2 and seq.recruit+512<=t:
                assert np.allclose(rescore(seq,past),first[1])
                swapped=rescore(seq,past[:,:,[3,2,1,0,4]]).argmin(1)
            assert np.allclose(rescore(static,past),rescore(static,past[:,:,[0,3,2,1,4]]))
        labels=np.array([first[0],second[0],np.zeros(64,int),context[t:t+64],direction])
        out=[b.predict(obs,a[t:t+64],gauge[t:t+64],k) for b,k in zip(banks,labels)]
        output.append((labels,np.stack([v[0] for v in out]),np.stack([v[1] for v in out]),np.stack([v[2] for v in out]),swapped,first[1]))
    return [np.concatenate(v,axis=k) for v,k in zip(zip(*output),[1,2,2,1,0,0])],[seq.recruit,static.recruit]
def run(seed):
    x,a,gauge,goals,effects,context,lag=generate(seed)
    result,recruit=process(x,a,gauge,seed,context)
    if seed==33500:
        y=x[:,:8256].copy()
        y[:,8210:]*=-1
        alt,_=process(y,a[:8256],gauge[:8256],seed,context[:8256])
        for b,d,axis in zip(result,alt,[1,2,2,1,0,0]):
            assert np.allclose(b.swapaxes(0,axis)[:8210],d.swapaxes(0,axis)[:8210])
    labels,z,near,pred,swapped,scores=result
    pick=np.where((pred*goals).sum(2)>=0,1,-1)
    value=(effects*goals).sum(1)
    regret=abs(value)-pick*value
    mse=((near[:,:,:-1]-x[:,1:])**2).mean((1,3))
    switches=np.where(np.diff(context)!=0)[0]+1
    late=np.arange(16384,32767)
    early=np.arange(16384)
    change=np.concatenate([np.arange(b,min(b+64,32767)) for b in switches if 16384<=b<32767])
    def stats(ix):
        return [regret[:,ix].mean(1),mse[:,ix].mean(1),(labels[:,ix]==context[ix]).mean(1)]
    windows=[stats(i) for i in [early,late,change]]
    r,s,acc=windows[1]
    back=windows[2][0]
    check=late[swapped[late]>=0]
    flip=(swapped[check]!=labels[0,check]).mean() if len(check) else 0.
    gates=np.stack([r<=.12,r<=r[3]+.05,r<=.5*r[1],r<=.5*r[2],s<=1.10*s[3],back<=back[3]+.10],1)
    def sample(i):
        return dict(t=i,x=x[:,i-4:i+1],goal=goals[i],truth=effects[i],actual=x[:,i+1],labels=labels[:,i],context=context[i],msg=z[:,:,i],near=near[:,:,i],pred=pred[:,i],pick=pick[:,i],loss=regret[:,i],reverse=swapped[i],scores=scores[i])
    return dict(seed=seed,lag=lag,recruit=recruit,switches=switches,flip=flip,windows=windows,gates=gates,passes=gates.all(1),private=bool(r[3]<=.12),order=bool(gates[0].all() and acc[0]>=.95 and flip>=.5),advantage=bool(r[0]+.05<=r[4]),examples=[sample(i) for i in [change[0],change[0]+4,late[regret[0,late].argmax()],late[(regret[1,late]-regret[0,late]).argmax()]]])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(33500,33520)],default=lambda x:x.tolist(),allow_nan=False))
