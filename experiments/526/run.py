from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
sys.path.insert(0,str(here.parent/'525'))
import importlib
base=importlib.import_module('experiments.525.run')
from pm7.integrated.r526.group import forecast,directions
def world(k):
    train,_=base.world(k)
    bank=next(base.stream(train[:579],k))[2][1,0]
    r=np.random.default_rng([526,k]);scenes=[]
    for j in range(16):
        start=int(r.integers(8,15));col=int(r.integers(28));mask=(np.arange(28)-col)%28<8
        y=np.zeros((2,24,28,28),np.uint8);moves=[]
        for i,d in enumerate(r.choice(np.delete(directions,4,0),2,replace=False)):
            pos=r.integers(0,28,2);turn=np.array([-d[1],d[0]])*r.choice([-1,1])
            tile=np.pad(base.images[k,48+2*j+i],((0,14),(0,14)))
            moves.append([*pos,*d,*turn])
            for m in range(2):
                for t in range(24):
                    loc=pos+t*d+m*max(0,t-start+1)*(turn-d)
                    y[m,t]=np.maximum(y[m,t],np.roll(tile,loc,axis=(0,1)))
        y=y/255;obs=y.copy();obs[:,start:start+4,: ,mask]=0
        scenes.append((y,obs,start,mask,moves))
    return bank,scenes
def run(k):
    bank,scenes=world(k);rows=[];samples=[];worst=-np.inf
    for j,(y,obs,start,mask,moves) in enumerate(scenes):
        both=[]
        for m in range(2):
            losses=[];power=[]
            for offset in (1,2,3,-2,6):
                t=start+offset;hist=obs[m,t-5:t+1]
                p,info=forecast(hist,bank);actual=y[m,t+1]
                loss=(p-actual)**2
                losses.append(np.stack([loss[:,:,mask].mean((1,2)),loss[:,:,~mask].mean((1,2)),loss.mean((1,2))]))
                power.append((actual[:,mask]**2).mean())
                extra=losses[-1][0,0]-losses[-1][0,5]
                if (j==0 and offset in (2,3)) or (m==1 and offset in (1,2) and extra>worst):
                    e=dict(scene=j,turned=m,t=t,start=start,mask=mask,history=hist,target=actual,out=p,cost=loss.mean((1,2)),info=info)
                    if j==0 and offset in (2,3):samples.append(e)
                    if m==1 and offset in (1,2) and extra>worst:worst=extra;fail=e
            L=np.stack(losses)
            both.append(dict(cost=np.stack([L[:2,0].mean(0),L[2,0],L[:3,1].mean(0),L[3:,2].mean(0)]),power=np.mean(power[:2])))
        rows.append(both)
    c=np.mean([[v['cost'] for v in pair] for pair in rows],0).reshape(8,7)
    return dict(seed=k,cost=c,power=np.mean([[v['power'] for v in pair] for pair in rows],0),scenes=rows,bank=bank,samples=samples+[fail],win=bool(c[4,0]<c[4,5]),pool=bool(c[4,0]<c[4,1]))
def estimate(rows):
    idx=np.random.default_rng([526,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(recovered=100*(1-c[:,[0,4]]/np.array([r['power'] for r in rows])[:,:,None]).mean(0),cost=c.mean(0),absolute=[[stat(v) for v in (x-x[:,:1]).T] for x in c.transpose(1,0,2)],effects=[[None if (v==0).any() else stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

