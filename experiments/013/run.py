"""Paired intervention on a delayed reversal cue."""
import sys,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'012'))
import run as base
# Keep the 012 optimizer and forward pass. Adapt its output shape and test metrics.
def train(p,x,y,test,actual,stops):
    m,v=[[np.zeros_like(z) for z in p] for _ in range(2)]
    history=[]
    for i in range(0,len(x),16):
        batch=x[i:i+16]
        h,out=predict(p,batch)
        de=(out-y[i:i+16])/out.size
        dh=(de@p[2].T)*(h>0)
        step=i//16+1
        for j,g in enumerate([batch.T@dh,dh.sum(0),h.T@de,de.sum(0)]):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            p[j]-=.01*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        if i+16 in stops:
            o=predict(p,test)[1]
            pred=o.reshape(24,2,-1,12)
            truth=actual.reshape(pred.shape)
            ok=pred.argmax(-1)==truth.argmax(-1)
            history.append(dict(n=i+16,acc=ok.mean(0).tolist(),paired=ok.all(1).mean(0).tolist(),
                                error=np.abs(pred-truth).mean((0,3)).tolist(),output=o[:6].tolist()))
    return history

predict=base.predict
def model(rng,d,o):
    return [rng.normal(0,np.sqrt(2/d),(d,32)),np.zeros(32),rng.normal(0,1/np.sqrt(32),(32,o)),np.zeros(o)]

def clips(rng,n=None):
    if n:
        start=rng.integers(12,size=n)
        direction=rng.choice([-1,1],n)
        cue=rng.random(n)<.125
    else:
        start,d,cue=np.indices((12,2,2)).reshape(3,-1)
        direction=2*d-1
    t=np.arange(7)
    pos=(start[:,None]+direction[:,None]*(t-2*cue[:,None]*np.maximum(t-3,0)))%12
    frame=np.eye(12)[pos]
    x=np.concatenate([frame[:,:3],(cue[:,None,None]*np.array([0,0,1])[None,:,None])],2)
    return x.reshape(len(x),39),frame[:,2:5].reshape(len(x),36),frame[:,6]

def simulate(seed):
    rng=np.random.default_rng(seed)
    x,y,_=clips(rng,8192)
    z,ideal,target=clips(rng,16384)
    test,ref,actual=clips(rng)
    p=model(rng,39,36)
    lower=train(p,x,y,test,ref,[8192])[0]
    def encode(raw,truth):
        est=np.eye(12)[predict(p,raw)[1].reshape(-1,3,12).argmax(2)].reshape(-1,36)
        return dict(short=est[:,:24],long=est[:,12:],perfectShort=truth[:,:24],perfectLong=truth[:,12:],direct=raw)
    a,b=encode(z,ideal),encode(test,ref)
    init=model(rng,24,12)
    hist={}
    diff={}
    for k,v in a.items():
        weights=[u.copy() for u in init] if k!='direct' else model(rng,39,12)
        hist[k]=train(weights,v,target,b[k],actual,[1024,4096,8192,16384])
        diff[k]=(b[k][::2]!=b[k][1::2]).any(1).mean()
    assert diff['perfectShort']==0 and diff['perfectLong']==1
    assert all(h['paired']==[0.] for h in hist['perfectShort'])
    return dict(seed=seed,lower=lower,history=hist,diff=diff,inputs={k:v[:6].astype(int).tolist() for k,v in b.items()},
                ref=ref[:6].astype(int).tolist(),actual=actual[:6].astype(int).tolist())
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([simulate(i) for i in range(220,240)],indent=2)+'\n')
