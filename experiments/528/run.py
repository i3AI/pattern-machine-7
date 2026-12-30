from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
parent=importlib.import_module("experiments.527.run")
from pm7.integrated.r528.look import practice_pairs,test
previous=json.loads((here.parent/'527/results.json').read_text())
def run(k):
    B,practice,scenes=parent.world(k)
    W=np.array(previous[k]['weights'][0])
    pairs=practice_pairs(practice,B,W,k)
    x=pairs[:,:9];beta=np.linalg.solve(x.T@x+np.eye(9),x.T@pairs[:,9])
    r=np.random.default_rng([528,k,1])
    records=[];samples=[];worst=-1
    for j,(y,obs,a,mask) in enumerate(scenes):
        t=a+2
        order=r.permutation(16)
        for m in range(2):
            v=obs[m,t-5:t+1]
            outs,original,act,info=test(v,y[m,t],B,W,beta,order)
            target=y[m,t+1];loss=((outs-target)**2).mean((1,2))
            cost=np.r_[loss[act],loss.mean(),((original-target)**2).mean(),loss.min()]
            records.append(dict(cost=cost,act=act,loss=loss))
            if j==0 or cost[0]-cost[-1]>worst:
                e=dict(scene=j,turned=m,t=t,history=v,actual=y[m,t],target=target,outputs=outs,original=original,act=act,loss=loss,cost=cost,info=info)
                if j==0:samples.append(e)
                if cost[0]-cost[-1]>worst:worst=cost[0]-cost[-1];fail=e
    c=np.mean([v['cost'] for v in records],0)
    cost=np.vstack([c,*[np.mean([v['cost'] for v in records[m::2]],0) for m in range(2)]])
    return dict(seed=k,cost=cost,beta=beta,records=records,samples=samples+[fail],win=bool(c[0]<c[5]),simple=bool(c[0]<c[1]))
def estimate(rows):
    idx=np.random.default_rng([528,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),effects=[[[stat(100*(1-x[:,a]/x[:,b])) for b in range(8)] for a in range(8)] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))



