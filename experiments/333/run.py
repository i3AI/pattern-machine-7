import json,sys,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.span_v1 import Span

def windows(x):return np.lib.stride_tricks.sliding_window_view(x,12,axis=0).swapaxes(1,2)
def linear(a,b,y):
    x=np.c_[a.reshape(len(a),-1),np.ones(len(a))]
    h=np.c_[b.reshape(len(b),-1),np.ones(len(b))]
    w=np.linalg.solve(np.eye(x.shape[1])+x.T@x,x.T@y.reshape(len(y),-1))
    assert np.allclose(x.T@(y.reshape(len(y),-1)-x@w),w)
    return (h@w).reshape(len(h),6,8)
def run(seed):
    rng=np.random.default_rng(seed)
    cycles=[]
    while len(cycles)<4:
        c=rng.permutation(8)
        if all(not any(np.array_equal(np.roll(c,j),a) for j in range(8)) for a in cycles):cycles.append(c)
    cycles=np.stack(cycles)
    render=np.linalg.qr(rng.normal(size=(8,8)))[0]
    path=render[cycles[:,(np.arange(8)[:,None]+np.arange(-7,5))%8]].reshape(32,12,8)
    route,phase=rng.integers(4),rng.integers(8)
    states=[]
    for t in range(12288):
        if t:
            if rng.random()<.025:
                current=cycles[route,phase]
                route=(route+rng.integers(1,4))%4
                phase=np.where(cycles[route]==current)[0][0]
            phase=(phase+1)%8
        states.append(route*8+phase)
    states=np.array(states)
    raw=render[cycles.ravel()[states]]+rng.normal(0,.1,(12288,8))
    learn,test=windows(raw[:8192]),windows(raw[8192:])
    labels=np.lib.stride_tricks.sliding_window_view(states[8192:],12)
    stable=(labels//8==labels[:,7,None]//8).all(1)
    truth=labels[:,7]
    assert np.array_equal(cycles.ravel()[labels[stable]],cycles[(truth[stable]//8)[:,None],(truth[stable,None]%8+np.arange(-7,5))%8])
    ids=[3,6,7];out=[4,5,8,9,10,11]
    span=Span();key=Span(ids);sample=np.empty((64,12,8))
    for i,x in enumerate(learn):
        span.observe(x);key.observe(x)
        j=i if i<64 else rng.integers(i+1)
        if j<64:sample[j]=x
    assert span.count.sum()==len(learn)==key.count.sum()
    bank=span.means[:span.size]
    data=test[:,ids]
    predictions=[];phases=[];best=[]
    for memory,inputs,values in [(bank,ids,data),(bank,ids[1:],data[:,1:]),(bank,ids,data[:,[1,0,2]]),(sample,ids,data),(key.means[:key.size],ids,data)]:
        full,win=Span.read(memory,inputs,values)
        predictions.append(full[:,out])
        nearest=(((memory[:,None]-path)**2).sum((2,3))).argmin(1)
        phases.append(nearest[win]);best.append(win)
    assert np.allclose(data.mean(1),data[:,[1,0,2]].mean(1))
    a=learn[:,ids];y=learn[:,out]
    predictions.extend([linear(a,data,y),linear(a.mean(1),data.mean(1),y)])
    p=np.stack(predictions,1)
    actual=test[:,out]
    err=((p-actual[:,None])**2).sum(3)
    normal=err[:,:,:2].sum(2)
    swapped=((p[:,:,:2]-actual[:,None,[1,0]])**2).sum((2,3))
    rank=(normal<swapped)+.5*(normal==swapped)
    losses=np.stack([err[:,:,0],err[:,:,2:].mean(2)],2)
    total=losses.mean(0)
    acc=(np.stack(phases,1)[stable]==truth[stable,None]).mean(0)
    detect=rank[stable].mean(0)
    gates=[acc[0]>=.8,detect[0]>=.90,(total[0]<=.85*total[6]).all(),total[0,1]<=.9*total[2,1]]
    def example(i):
        return dict(t=i+8199,input=data[i],actual=actual[i],pred=p[i],stable=stable[i],label=truth[i],phase=np.array(phases)[:,i],winner=bank[best[0][i]],normal=normal[i],swapped=swapped[i])
    cases=[np.where(stable)[0][0],losses[:,0,1].argmax(),(losses[:,1,1]-losses[:,0,1]).argmax(),np.where(~stable)[0][0]]
    return dict(seed=seed,n=int(stable.sum()),counts=span.count,loss=total,stable=losses[stable].mean(0),switch=losses[~stable].mean(0),detect=detect,phase=acc,gates=gates,passes=all(gates),feedback=bool((total[0]<=.9*total[1]).all()),specific=bool((total[0]<=.95*total[3:6]).all()),examples=[example(i) for i in cases])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(33300,33320)],default=lambda x:x.tolist(),allow_nan=False))
