import numpy as np,json
from pathlib import Path
L=49152;W=8192;tick=np.arange(L)
def frequency(indices,outcome,window):
    n=np.arange(len(indices))
    a=np.searchsorted(indices,indices-window)
    b=np.r_[0,outcome.cumsum()]
    return (.5+b[:-1]-b[a])/(1+n-a)
def online(h,y,actual,events,window):
    # Audit implementation. Each candidate only reads earlier outcomes.
    score=np.zeros((L,64));delta=np.zeros((L,6));given=np.full(L,.5)
    for j in range(6):
        for k in range(2**j):
            ix=np.where(h%2**j==k)[0]
            c=2**j+k
            if events:
                v=np.r_[0,0,0,y[ix]]
                state=4*v[:-3]+2*v[1:-2]+v[2:-1]
            else:state=h[ix]>>j&7
            p=np.zeros(len(ix))
            for b in range(8):
                mask=state==b;ii=ix[mask]
                p[mask]=frequency(ii,y[ii],window)
            delta[ix,j]=p-.5
            mask=actual[ix]==c
            given[ix[mask]]=p[mask]
            score[ix,c]=np.log(2*np.where(y[ix],p,1-p))
    acc=np.vstack([np.zeros(64),np.cumsum(score,axis=0)])
    score=acc[:-1]-acc[np.maximum(0,tick-window)]
    score-=score.max(1,keepdims=True);np.exp(score,out=score);score/=score.sum(1,keepdims=True)
    ids=np.array([2**j+h%2**j for j in range(6)]).T
    pred=.5+(delta*np.take_along_axis(score,ids,axis=1)).sum(1)
    return pred,score[tick,actual],given,score.argmax(1)
def check(h,y,pred):
    scores=np.zeros(64);n=np.zeros((64,8));a=n.copy();history=np.zeros(64,int)
    ring=[];depth=2**np.arange(6)
    for t in range(W+256):
        if t>W:
            old,z,b,change=ring[t-W-1]
            n[old,z]-=1;a[old,z]-=b;scores[old]-=change
        ids=depth+h[t]%depth;z=history[ids]
        probs=(a[ids,z]+.5)/(n[ids,z]+1)
        w=np.exp(scores-scores.max());w/=w.sum()
        assert abs(.5+w[ids]@(probs-.5)-pred[t])<1e-9
        b=y[t];change=np.log(2*np.where(b,probs,1-probs))
        scores[ids]+=change;a[ids,z]+=b;n[ids,z]+=1;history[ids]=(2*z+b)%8
        ring.append((ids,z,b,change))
def world(seed,which):
    rng=np.random.default_rng(seed)
    key=rng.choice(16,2,replace=False)
    high=np.zeros((2,8),bool)
    for r in high:r[rng.choice(8,2,replace=False)]=True
    mode=((tick>=16384)&(tick<32768)&(which=='change')).astype(int)
    actual=16+key[mode];x=int(rng.integers(256));mem=[0,0]
    y=np.zeros(L,int);h=y.copy();truth=np.full(L,.5);prior=y.copy()
    for t,u in enumerate(rng.random(L)):
        h[t]=x;j=mode[t];prior[t]=mem[j]
        if actual[t]==16+x%16 and which!='fair':truth[t]=.85 if high[j,mem[j]] else .25
        b=y[t]=int(u<truth[t])
        for r in (0,1):
            if x%16==key[r]:mem[r]=(mem[r]*2+b)%8
        x=(2*x+b)%256
    p,weight,given,best=online(h,y,actual,True,W)
    if seed==1420 and which=='change':check(h,y,p)
    flat=np.zeros(L)
    for c in range(256):
        ix=tick[h==c];flat[ix]=frequency(ix,y[ix],W)
    lifetime,lw,_,_=online(h,y,actual,True,L)
    raw,rw,_,_=online(h,y,actual,False,W)
    masks=actual==16+h%16
    demo=[int(tick[masks&(tick>=u)][0]) for u in (1024,15000,16448,31000,32832,47000)]
    def stats(z,w=None):
        def interval(l,r):
            q=slice(l,r);idx=tick[q][masks[q]]
            return dict(error=((z[q]-y[q])**2).mean(),distance=((z[idx]-truth[idx])**2).mean(),
                weight=None if w is None else w[idx].mean())
        return dict(all=interval(0,L),phases=[dict(early=interval(u,u+2048),late=interval(u+12288,u+16384)) for u in range(0,L,16384)],
            examples=z[demo].round(6).tolist())
    models=dict(recent=stats(p,weight),lifetime=stats(lifetime,lw),raw=stats(raw,rw),flat=stats(flat),given=stats(given),fair=stats(np.full(L,.5)))
    return dict(models=models,examples=[dict(t=t,h=int(h[t]),trigger=int(actual[t]-16),history=int(prior[t]),actual=int(y[t]),truth=truth[t],
        best=int(best[t]),weight=weight[t],input=y[t-128:t].tolist()) for t in demo])
if __name__=='__main__':
    (Path(__file__).with_name('results.json')).write_text(json.dumps([dict(seed=i,**{a:world(i,a) for a in ['change','steady','fair']}) for i in range(1420,1440)]))
