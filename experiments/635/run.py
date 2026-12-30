from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r634.context import Context
old=importlib.import_module('experiments.631.run')
def source(k):
    rng=np.random.default_rng([635,k]);A=np.linalg.qr(rng.normal(size=(9,9)))[0]
    order=np.stack([rng.permutation(8) for _ in range(4)]);rule=0
    yield A,order
    for t in range(3584):
        flip=rng.random()<.015
        if flip:rule=(rule+rng.integers(1,4))%4
        c=rng.integers(8);d=order[rule,c]
        j=rng.choice(range(48) if t<2048 else range(48,88) if t<3072 else range(88,112))
        a=old.roll(old.images[k,j]/255,rng.integers(0,14,2))
        if 2560<=t<3072:a=rng.integers(0,2,(14,14)).astype(float)
        yield j,a,old.roll(a,old.moves[d]),d,rule,int(flip),rng.permutation(196),c
from pm7.integrated.r635.plan import policies,decide
from collections import deque
def groups(trace):
    return [np.arange(t,t+512) for t in range(0,2048,512)]+[np.where(trace[:,2])[0]]
def run(k):
    stream=source(k);A,order=next(stream);u=Context();cost=[];cases={};trace=[];buf=deque(maxlen=64)
    rng=np.random.default_rng([635,1,k]);age=100
    for t,(j,a,y,d,rule,flip,idx,c) in enumerate(stream):
        age=0 if flip else age+1
        if t>=1472:
            P=policies(u,rule) if t>=1536 else None
            if P is None:
                B=u.high.W[u.high.last];base=(np.arange(12)<u.low.size)/u.low.size
                den=B.sum(-1,keepdims=True)
                live=.85*np.where(den>0,B/np.maximum(den,1e-200),base)+.15*base
            else:
                live=P[0];goal=rng.choice([-1,1],2);target=old.roll(a,goal)
                choices,steps,pred,out,errors,first=decide(a,target,P,buf[0],u.low.W,A,order[rule],rng.integers(64))
                loss=np.square(out-target.ravel()).mean(1);hit=(steps==goal).all(1)
                cost.append([loss,hit,errors]);trace.append([rule,c,int(age<8),*goal,*choices])
                g=(t-1536)//512;diff=loss[0]-loss[4]
                if g not in cases or diff>cases[g][0]:
                    item=dict(t=t,a=a,target=target,choices=choices,pred=pred.reshape(-1,14,14),out=out.reshape(-1,14,14),first=first.reshape(-1,14,14),p=live,rule=rule)
                    cases[g]=(diff,item if g not in cases else cases[g][1],item)
            buf.append(live)
        u.update(old.patch(a)@A,y.ravel(),c,rule)
    trace=np.array(trace);cost=np.stack(cost);bins=groups(trace)
    avg=np.stack([cost[i].mean(0) for i in bins])
    return dict(k=k,order=order,trace=trace,count=list(map(len,bins)),cost=avg[:,0],hit=avg[:,1],error=avg[:,2],win=avg[:,0,0]<avg[:,0,4],samples=[s for g in range(4) for s in cases[g][1:]]),cost
def stats(rows):
    idx=np.random.default_rng([635,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

