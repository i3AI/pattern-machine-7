from pathlib import Path
import numpy as np,json,sys,importlib.util
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
spec=importlib.util.spec_from_file_location('experiment492',here.parent/'492/run.py');prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r493.reciprocal import System
from pm7.integrated.r491.frame import decide
names=['Command','Reciprocal','Frozen','Shuffled','Recent']
U=prev.U;I=np.arange(8)
def probe(data,t,B,W):
    v,u,L,M,q,mask,y,labels,noise=data
    mat=L[t];x=np.where(mask,q@mat.T,0);idx=np.arange(len(q))
    goal=y[idx,labels]@mat.T;truth=y@mat.T
    pred=np.stack([decide(w,I,x@b,x,U)@b.T for b,w in zip(B,W)])
    choices=((pred-goal[None,:,None])**2).sum(3).argmin(2)
    cost=((truth+(noise@mat.T)[:,None]-goal[:,None])**2).sum(2)
    err=cost[idx,choices];random=cost.mean();oracle=cost[idx,labels].mean()
    samples=[]
    for j in [0,1,2,int((err[1]-err[0]).argmax())]:
        c=choices[:,j]
        samples.append(dict(i=j,x=x[j],goal=goal[j],chosen=c,forecast=pred[np.arange(5),j,c],actual=truth[j,c]+noise[j]@mat.T,error=err[:,j],target=labels[j]))
    return dict(t=t,frame=B,agreement=(B*(mat@M)).sum(2).mean(1),score=100*(random-err.mean(1))/(random-oracle),selected=choices,samples=samples)
def run():
    data=[prev.world(k) for k in range(24)]
    v=np.stack([z[0] for z in data]);u=np.stack([z[1] for z in data])
    rows=[dict(seed=k,rows=[],online=[]) for k in range(24)]
    sys=System(24);errors=[]
    for i in range(7168):
        p,b,h=sys.tick(v[:,i],u[:,i],v[:,i+1])
        p=p.reshape(5,24,8).transpose(1,0,2)
        errors.append((np.nan_to_num(p-v[:,i+1,None])**2).sum(2)/6)
        if i+1 in prev.times:
            W=sys.fit().reshape(5,24,8,81);B=sys.sensors.B.reshape(5,24,8,8)
            for k,row in enumerate(rows):
                row['rows'].append(probe(data[k],i+1,B[:,k],W[:,k]))
                row['online'].append(dict(i=i,input=np.nan_to_num(v[k,i]),action=u[k,i],visible=np.isfinite(v[k,i+1]),truth=np.nan_to_num(v[k,i+1]),pred=p[k],teach=b[k::24],latent=h[k::24]))
            print(i+1,flush=True)
    E=np.stack(errors,1).reshape(24,112,64,5).mean(2)
    for j,row in enumerate(rows):
        row['error']=E[j]
        a=np.mean([row['rows'][k]['score'] for k in (3,4)],0)
        row['better']=bool(a[1]>a[0]);row['grounded']=bool(E[j,64:96,1].mean()<E[j,64:96,0].mean())
    return rows
def stats(rows):
    past=json.loads((here.parent/'492/results.json').read_text())
    d=np.array([[q['score'] for q in r['rows']] for r in rows])
    historical=np.array([[q['score'] for q in r['rows']] for r in past])[:,:,[0,2,4]]
    a=np.concatenate([d,historical],2)
    mean=a[:,3:5].mean(1);e=np.array([r['error'] for r in rows])[:,64:96].mean(1)
    idx=np.random.default_rng([493,2]).integers(0,len(rows),(50000,len(rows)))
    def pack(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975],axis=0)
        return np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0)],-1)
    return dict(delta=pack(mean[:,1:2]-mean),retained=pack(a[:,-1]-a[:,0]),sensing=pack(100*(1-e[:,1:2]/e)),mean=a.mean(0),change=mean.mean(0),mse=e.mean(0),commands=U)
if __name__=='__main__':
    rows=run()
    for key,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
