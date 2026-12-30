from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r547.feedback import predict,record,group
from pm7.integrated.r546.unit import inputs_at,image
movies=importlib.import_module('experiments.535.run')
def world(k):
    r=np.random.default_rng([547,k])
    y=[movies.world(k)];masks=[]
    for n in (4,12):
        for _ in range(8):
            digits=np.zeros((24,28,28))
            for i in r.choice(112,n,replace=False):
                b=np.pad(movies.images[k,i]/255,((0,14),(0,14)))
                pos=r.integers(28,size=2)
                speed=r.choice([(u,v) for u in (-1,0,1) for v in (-1,0,1) if u or v])
                for t in range(24):digits[t]=np.maximum(digits[t],np.roll(b,pos+t*speed,(0,1)))
            w=np.zeros((28,28));old=w;waves=[]
            ids=r.choice(784,n,replace=False)
            phase=r.uniform(0,2*np.pi,n);freq=r.uniform(.2,1.2,n)
            for t in range(24):
                lap=sum(np.roll(w,s,a) for s in (-1,1) for a in (0,1))-4*w
                w,old=w+.96*(w-old)+.18*lap,w
                w.flat[ids]+=.4*np.sin(phase+t*freq)
                waves.append(.5+.25*np.tanh(w))
            mask=np.indices((28,28))[r.integers(2)]//14==r.integers(2)
            y.append(np.where(mask,.25+.5*digits,waves))
            masks.append(group(mask)[:,0])
    return np.concatenate(y),np.array(masks)
def streams(y):
    live=record(y)
    from pm7.integrated.r546.unit import watch
    snaps=[]
    frozen=dict(watch(y[:1152],{1152},range(1152),snaps))
    for t in range(1152,len(y)):
        x,p=inputs_at(y[t],y[t-1])
        frozen[t]=np.stack([image(p+x@w) for w in snaps[0]]).clip(0,1)
    return frozen,live
def run(k):
    y,masks=world(k)
    costs=[];values=[];samples=[];weights=[]
    for i,outs in enumerate(streams(y)):
        for h in (1,3):
            err=[];worst=-np.inf;gains=[]
            for t,out,g,z,w in predict(y,outs,h,None if i else 1152):
                if t<1152 or t%24 not in (4,8,12,16):continue
                m=masks[(t-1152)//24]
                v=np.stack([group((a-y[t+h])**2).mean(1) for a in out])
                err.append(np.stack([v[:,a].mean(1) for a in (m,~m)]))
                gains.append(g)
                loss=(v[0]-v[4]).mean()
                e=dict(t=t,x=y[t-1:t+1],out=out,target=y[t+h],g=g,z=z,w=w)
                if t in (1156,1348):samples.append(e)
                if loss>worst:fail=e;worst=loss
            samples.append(fail)
            a=np.array(err);values.append(a);weights.append(gains)
            costs.extend([a.mean((0,1)),*a.mean(0),a[:32].mean((0,1)),a[32:].mean((0,1))])
    return dict(seed=k,cost=costs,values=values,gains=weights,samples=samples,win=[costs[i][0]<costs[i][4] for i in (0,5,10,15)])
def estimate(rows):
    draws=np.random.default_rng([547,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),effects=[[stat(a-x[:,0]) for a in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

