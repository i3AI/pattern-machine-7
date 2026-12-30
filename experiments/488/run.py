from pathlib import Path
import sys,json,copy,importlib.util
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous',here.parent/'486/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r488.recursive import Stack,sign
ages=[2048,32768]
def inputs():
    s,m,d=map(np.stack,zip(*(prev.world(k) for k in prev.seeds)))
    return s.reshape(16,-1,4,8),m.reshape(16,-1,4,8)
def evaluate(unit,s,m):
    learner=copy.deepcopy(unit)
    slow,fast,prior,state,emitted=[np.stack(u,1) for u in zip(*(learner.group(np.where(m[:,i],s[:,i],np.nan),i//128%2) for i in range(512)))]
    shifted=np.roll(slow[:,:,0].reshape(16,4,128,8),64,axis=2).reshape(16,512,8)
    slow=np.concatenate([slow,shifted[:,:,None]],2)
    y=sign(s);target=y.mean(2)
    loss=np.where(m[:,:,0,None,:],0,(slow-target[:,:,None])**2).sum(3)/2
    fast_loss=np.where(m[:,:,:,None,:],0,(fast-y[:,:,:,None])**2).sum(4).mean(2)/2
    rows=[]
    for j in range(16):
        v=loss[j].reshape(4,128,7)
        worst=int((loss[j,:,0]-loss[j,:,1]).argmax())
        samples=[]
        for i in [0,15,127,128,255,256,271,383,384,399,511,worst]:
            samples.append(dict(i=i,truth=s[j,i],mask=m[j,i,0],slow=slow[j,i],fast=fast[j,i],prior=prior[j,i],state=state[j,i],emitted=emitted[j,i],target=target[j,i]))
        rows.append(dict(visits=v.mean(1),early=v[2:,:16].mean(1),fast=fast_loss[j].reshape(4,128,3).mean(1),samples=samples,loss=loss[j],fast_loss=fast_loss[j]))
    return rows
def stats(rows):
    idx=np.random.default_rng([488,2]).integers(0,16,(50000,16));out={}
    for key in ['visits','early','fast']:
        a=np.array([[z[key] for z in r['scores']] for r in rows])
        if key!='early':a=(a[:,:,:2]+a[:,:,2:])/2
        gain=100*(1-a[:,:,:,:1]/a[:,:,:,1:])
        g=np.concatenate([gain,gain.mean(2,keepdims=True)],2)
        lo,hi=np.percentile(g[idx].mean(1),[2.5,97.5],axis=0)
        out[key]=dict(error=a.mean(0),effect=np.stack([g.mean(0),lo,hi,(g>0).sum(0),g.min(0)],-1))
    return out
def run():
    s,m=inputs();unit=Stack(16);rows=[dict(seed=k,scores=[]) for k in prev.seeds]
    for i in range(8192):
        unit.group(np.where(m[:,i],s[:,i],np.nan),i//256%2)
        if 4*(i+1) in ages:
            for r,q in zip(rows,evaluate(unit,s[:,8192:],m[:,8192:])):r['scores'].append(q)
            print(4*(i+1),flush=True)
    for r in rows:
        v=r['scores'][1]['visits'];a=(v[0:2]+v[2:])/2
        r['direct']=bool((a[:,0]/a[:,1]).mean()<1)
        r['timing']=bool((a[:,0]<a[:,6]).all())
    return rows
if __name__=='__main__':
    rows=run()
    for name,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda x:x.tolist(),allow_nan=False))
