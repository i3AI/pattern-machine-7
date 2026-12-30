from pathlib import Path
import numpy as np,json,sys,importlib.util
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
spec=importlib.util.spec_from_file_location('experiment493',here.parent/'493/run.py');prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r494.planning import *
from pm7.integrated.r491.frame import stats,fit
names=['Internal','Loop','Greedy','Additive','Command','Window','Ideal','Physics','Uniform']
times=[4095,4160,6143,7168]
def snapshots():
    data=[prev.prev.world(k) for k in range(24)]
    v=np.stack([d[0] for d in data]);u=np.stack([d[1] for d in data])
    net=prev.System(24)
    old=json.loads((here.parent/'493/results.json').read_text())
    for j in range(7168):
        net.tick(v[:,j],u[:,j],v[:,j+1])
        t=j+1
        if t not in times:continue
        B=net.sensors.B.reshape(5,24,8,8);W=net.fit().reshape(5,24,8,81)
        for k,d in enumerate(data):
            rec=old[k]['rows'][prev.prev.times.index(t)]
            z=prev.probe(d,t,B[:,k],W[:,k])
            assert rec['selected']==z['selected'].tolist()
            np.testing.assert_allclose(rec['frame'],B[:,k],atol=1.e-10)
            readings,actions,L,M,*_=d
            r=np.nan_to_num(readings[t-256:t])
            w=fit(stats(r,actions[t-256:t],r,readings[t-255:t+1]),81)
            ideal=L@M
            a,b=prev.prev.sample(readings[:t+1],actions[:t],ideal[:t+1],True)
            iw=prev.prev.solve(a,b)
            yield t,k,d,[(B[1,k],W[1,k])]*4+[(B[0,k],W[0,k]),(np.eye(8),w),(ideal[t],iw)]
def tasks(k,d):
    rng=np.random.default_rng([494,k])
    commands=rng.choice(112,4,replace=False);U=prev.U[commands]
    ids=rng.choice(256,64,replace=False)
    M,T,q=prev.prev.old.world(k)[-1]
    a=.68*np.eye(8)+.12*np.roll(np.eye(8),1,axis=0)+.55*np.einsum('ki,ijh->kjh',U,T)
    b=U@M.T
    for H in [2,4]:
        target=rng.integers(4**H,size=64);noise=.08*rng.normal(size=(64,H,8))
        truth=paths(q[ids],a,b,H)
        actual=paths(q[ids],a,b,H,noise)
        yield H,commands,ids,target,truth,actual,noise
def evaluate(k,t,d,models):
    v,u,L,M,q,mask,*_=d;mat=L[t];out=[];idx=np.arange(64)
    for H,commands,ids,target,truth,actual,_ in tasks(k,d):
        goal=truth[idx,target]@mat.T;actual=actual@mat.T
        x=np.where(mask[ids],q[ids]@mat.T,0)
        err=((actual-goal[:,None])**2).sum(2)
        choice,pred=map(np.stack,zip(*[score_plan(x,goal,B,W,prev.U[commands],H,name) for name,(B,W) in zip(names,models)]))
        choice=np.vstack([choice,target]);pred=np.concatenate([pred,goal[None]])
        loss=err[idx,choice];avg=np.r_[loss.mean(1),err.mean()]
        samples=[]
        for j in [0,1,int((loss[0]-loss[2]).argmax())]:
            samples.append(dict(i=j,x=x[j],goal=goal[j],pred=pred[:,j],actual=actual[j,choice[:,j]],choice=choice[:,j],loss=loss[:,j]))
        out.append(dict(H=H,t=t,commands=prev.U[commands],cost=avg,score=100*(avg[-1]-avg)/(avg[-1]-avg[-2]),choice=choice,first=(choice//4**(H-1)==target//4**(H-1)).mean(1),exact=(choice==target).mean(1),samples=samples))
    return out
def estimate(rows):
    a=np.array([[[q['score'] for q in block] for block in r['blocks']] for r in rows])
    z=a[:,[0,2,3]].mean(1);diff=z[:,:,:1]-z
    idx=np.random.default_rng([494,2]).integers(0,24,(50000,24))
    lo,hi=np.quantile(diff[idx].mean(1),[.025,.975],axis=0)
    return dict(mean=a.mean(0),settled=z.mean(0),delta=np.stack([diff.mean(0),lo,hi,(diff>0).sum(0),diff.min(0)],-1))
if __name__=='__main__':
    rows=[dict(seed=k,blocks=[]) for k in range(24)]
    for t,k,d,models in snapshots():
        rows[k]['blocks'].append(evaluate(k,t,d,models))
        if k==23:print(t,flush=True)
    for row in rows:
        v=np.mean([row['blocks'][j][1]['score'] for j in [0,2,3]],0)
        row.update(greedy=bool(v[0]>v[2]),window=bool(v[0]>v[5]))
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
