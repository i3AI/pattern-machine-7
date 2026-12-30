from pathlib import Path
import sys,json,copy,importlib.util
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous',here.parent/'488/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r489.teaching import Network,sign
seeds=prev.prev.seeds
def evaluate(unit,s,m,old,t):
    learner=copy.deepcopy(unit)
    slow,fast,prior,state,h=[np.stack(z,1) for z in zip(*(learner.block(np.where(m[:,i],s[:,i],np.nan)) for i in range(512)))]
    y=sign(s);target=y.mean(2)
    loss=np.where(m[:,:,0,None,:],0,(slow-target[:,:,None])**2).sum(3)/2
    f=np.where(m[:,:,:,None,:],0,(fast-y[:,:,:,None])**2).sum(4).mean(2)/2
    rows=[]
    for j in range(16):
        o=old[j]['scores'][t]
        a=np.c_[loss[j],np.array(o['loss'])[:,1]]
        b=np.c_[f[j],np.array(o['fast_loss'])[:,2]]
        v=a.reshape(4,128,6);w=b.reshape(4,128,4)
        worst=int((a[:,0]-a[:,1]).argmax())
        samples=[]
        for i in [0,15,127,128,255,256,271,383,384,399,511,worst]:
            samples.append(dict(i=i,truth=s[j,i],mask=m[j,i,0],slow=slow[j,i],fast=fast[j,i],prior=prior[j,i],state=state[j,i],hidden=h[j,i],target=target[j,i]))
        rows.append(dict(visits=v.mean(1),early=v[2:,:16].mean(1),fast=w.mean(1),startfast=w[2:,:16].mean(1),samples=samples,loss=a,fast_loss=b))
    return rows
def stats(rows):
    idx=np.random.default_rng([489,2]).integers(0,16,(50000,16));out={}
    for key in ['visits','early','fast','startfast']:
        a=np.array([[z[key] for z in r['scores']] for r in rows])
        if key in ('visits','fast'):a=(a[:,:,:2]+a[:,:,2:])/2
        gain=100*(1-a[:,:,:,:1]/a[:,:,:,1:])
        g=np.concatenate([gain,gain.mean(2,keepdims=True)],2)
        lo,hi=np.percentile(g[idx].mean(1),[2.5,97.5],axis=0)
        out[key]=dict(error=a.mean(0),effect=np.stack([g.mean(0),lo,hi,(g>0).sum(0),g.min(0)],-1))
    return out
def run():
    old=json.loads((here.parent/'488/results.json').read_text())
    s,m=prev.inputs();unit=Network(seeds);rows=[dict(seed=k,scores=[]) for k in seeds]
    for i in range(8192):
        unit.block(np.where(m[:,i],s[:,i],np.nan))
        if 4*(i+1) in prev.ages:
            for r,q in zip(rows,evaluate(unit,s[:,8192:],m[:,8192:],old,int(i>511))):r['scores'].append(q)
            print(4*(i+1),flush=True)
    for r in rows:
        v=r['scores'][1]['visits'];a=(v[0:2]+v[2:])/2
        r['credit']=bool((a[:,0]/a[:,1]).mean()<1)
        r['direct']=bool((a[:,0]/a[:,3]).mean()<1)
    return rows
if __name__=='__main__':
    rows=run()
    for name,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda x:x.tolist(),allow_nan=False))
