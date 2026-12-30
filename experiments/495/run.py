from pathlib import Path
import numpy as np,json,sys,importlib.util
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
spec=importlib.util.spec_from_file_location('experiment494',here.parent/'494/run.py');prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r495.groups import group,pairs,plan
names=['Predictive','Last','Random','Flat','Full','Uniform']
def tasks(k,d):
    H,commands,ids,target,truth,actual,noise=list(prev.tasks(k,d))[1]
    U=prev.prev.U[commands];yield H,U,ids,target,truth,actual,noise
    M,T,q=prev.prev.prev.old.world(k)[-1]
    a=.68*np.eye(8)+.12*np.roll(np.eye(8),1,axis=0)+.55*np.einsum('ki,ijh->kjh',U,T)
    b=U@M.T
    rng=np.random.default_rng([495,k,6]);target=rng.integers(4096,size=64);noise=.08*rng.normal(size=(64,6,8))
    yield 6,U,ids,target,prev.paths(q[ids],a,b,6),prev.paths(q[ids],a,b,6,noise),noise
def run():
    past=json.loads((here.parent/'494/results.json').read_text())
    rows=[dict(seed=k,blocks=[]) for k in range(24)]
    for t,k,d,models in prev.snapshots():
        r=rows[k];B,W=models[0];mat=d[2][t];idx=np.arange(64);block=[]
        U=prev.prev.U[np.random.default_rng([494,k]).choice(112,4,replace=False)]
        if not r['blocks']:
            rng=np.random.default_rng([495,k]);g,z=group(*pairs(W,U),rng)
            r.update(groups=g,rep=z,commands=U,flat=[rng.choice(4**h,2*4**(h//2),replace=False) for h in (4,6)])
        for i,(H,cmd,ids,target,truth,actual,noise) in enumerate(tasks(k,d)):
            assert np.array_equal(U,cmd)
            x=np.where(d[5][ids],d[4][ids]@mat.T,0)
            goal=truth[idx,target];err=((actual-goal[:,None])**2).sum(2)
            choice,pred=plan(x,goal@mat.T,B,W,U,H,r['groups'],r['rep'],r['flat'][i])
            if i==0:assert choice[4].tolist()==past[k]['blocks'][len(r['blocks'])][1]['choice'][0]
            loss=err[idx,choice];avg=np.r_[loss.mean(1),err.mean()]
            score=100*(avg[-1]-avg)/(avg[-1]-err[idx,target].mean())
            samples=[]
            for j in [0,1,int((loss[0]-loss[4]).argmax())]:
                samples.append(dict(i=j,x=x[j],goal=goal[j]@mat.T,pred=pred[:,j],actual=actual[j,choice[:,j]]@mat.T,choice=choice[:,j],loss=loss[:,j],target=target[j]))
            block.append(dict(H=H,t=t,cost=avg,score=score,choice=choice,exact=(choice==target).mean(1),samples=samples))
        r['blocks'].append(block)
        if k==23:print(t,flush=True)
    for r in rows:
        a=np.mean([z[1]['score'] for z in r['blocks'][2:]],0);r.update(last=bool(a[0]>a[1]),flatwin=bool(a[0]>a[3]))
    return rows
def estimate(rows):
    z=np.array([[[q['score'] for q in b] for b in r['blocks']] for r in rows])
    a=z[:,2:].mean(1);d=a[:,:,:1]-a
    idx=np.random.default_rng([495,2]).integers(0,24,(50000,24))
    lo,hi=np.quantile(d[idx].mean(1),[.025,.975],axis=0)
    return dict(mean=z.mean(0),late=a.mean(0),delta=np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0)],-1))
if __name__=='__main__':
    rows=run()
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
