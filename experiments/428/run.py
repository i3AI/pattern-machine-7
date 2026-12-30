from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.context_v1 import Network
def stream(seed,kind):
    rng=np.random.default_rng(seed)
    sizes=rng.integers(24,41,12);phase=np.repeat(np.arange(12),sizes)
    label=(phase+rng.integers(2))%2
    n=len(label);coin=rng.integers(2,size=n)
    if kind=='motor':
        x=rng.normal(size=(n,256,8))
        w=np.stack([np.linalg.qr(rng.normal(size=(8,8)))[0] for _ in range(2)])
        y=x@w[label]+rng.normal(0,.1,x.shape)
    else:
        sources=[(here.parent/f).read_bytes() for f in ['223/corpus.txt','427/code.txt']]
        z=np.empty((n,256),np.uint8)
        for j,s in enumerate(sources):
            count=(label==j).sum()
            z[label==j]=np.frombuffer(s[:count*256],np.uint8).reshape(count,256)
        y=np.unpackbits(z[:,:,None],axis=2).astype(float)*2-1
        x=np.roll(y.reshape(-1,8),1,0).reshape(y.shape);x[0,0]=0
    return np.concatenate([np.ones((n,256,1)),x],2),y,phase,label,coin

def run(seed,kind):
    x,y,phase,label,coin=stream(seed,kind)
    net=Network(9,8);log=[];examples=[]
    start=np.r_[0,np.flatnonzero(np.diff(phase))+1]
    keep=set([start[2],start[2]+1,start[3]+2,start[7],len(phase)-1])
    for i,(a,b) in enumerate(zip(x,y)):
        p=net.predict(a,label[i]);sel=net.select.copy()
        if i in keep:
            weights=[z[j].w for z,j in zip(net.rules,sel)]
            centers=np.array(net.routers[0].centers)
        signals=net.learn(a,b,coin[i])
        if i in keep:
            examples.append(dict(t=i,x=a[0],target=b[0],pred=p[0],weights=weights,centers=centers,signal=signals[0],dist=((centers-signals[0])**2).sum(1)))
        log.append([phase[i],label[i],*sel[:3],*net.select[:3],*((p-b[:,None])**2).mean((0,2))])
    l=np.array(log);idx=np.arange(len(l))
    active=phase>=2;k=idx-start[phase];end=np.r_[start[1:],len(l)][phase]-idx
    masks=[active&(k>=1)&(k<4),active&(end<=8),active,active&(k==0)]
    s=np.array([l[m,8:].mean(0) for m in masks]);e,t,u,_=s
    gates=(e<=.95*e[5])&(u<=.97*min(u[2],u[4]))&(t<=1.05*t[3]+.005)
    acc=(l[active,2:5]==label[active,None]).mean(0)
    return dict(seed=seed,kind=kind,log=l,examples=examples,score=s,accuracy=np.maximum(acc,1-acc),gates=gates,passes=bool(gates[0]),viable=bool(e[3]<=.95*e[5]),beats=bool(u[0]<=.9*u[1]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i,k) for k in ('motor','text') for i in range(42800,42820)],default=lambda x:x.tolist(),allow_nan=False))
