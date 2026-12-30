from pathlib import Path
import numpy as np,sys,json,importlib.util
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
spec=importlib.util.spec_from_file_location('prior',here.parent/'483/run.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
from pm7.integrated.r485.combined import stream
def data(seeds):
    w=[prior.world(seed) for seed in seeds]
    s=np.concatenate([g for g,m in w]);mask=np.repeat(np.stack([m for g,m in w]),2,0)
    j=np.arange(8192)
    slots=np.stack([np.r_[j[:512],np.random.default_rng([seed,484]).integers(0,j[512:]+1)] for seed in seeds])
    return s,mask,np.repeat(slots,2,0)
def score(loss):
    v=loss.reshape(2,4,2048,2,7)
    means=v.mean(2);tail=v[:,:,1024:].mean(2);start=v[:,2:,:128].mean(2)
    life=(means[:,:2]+means[:,2:])/2
    gates=[];z=life[0,:,1]
    for j in (0,1):
        gain=1-life[...,j]/life[...,6];c=z[:,2:4];a=z[:,j,None]
        gates.append([*(gain[0]>=.05).ravel(),*(gain[0,:,0]-gain[1,:,0]>=.03),*(tail[0,:,:,j]<=1.05*tail[0,:,:,3]+.005).ravel(),*(start[0,:,:,j]<=1.15*start[0,:,:,3]+.01).ravel(),(a<=.98*c).all(1).any(),(a<=1.02*c+.005).all()])
    return dict(visits=means,tail=tail,start=start,life=life,gates=gates,live=all(gates[0]),late=all(gates[1]),history=any(z[:,0]<=.98*z[:,1]) and all(z[:,0]<=1.02*z[:,1]+.005))
def run(seeds):
    s,mask,slots=data(seeds);loss=[];samples=[]
    for t,(p,tr) in enumerate(stream(np.where(mask,s,np.nan),slots)):
        loss.append(np.where(mask[:,t,None,None],0,(p-s[:,t,None,None])**2).sum(-1)/2)
        if t%512 in (0,127):samples.append((t,p,tr))
    loss=np.stack(loss,1)
    rows=[]
    for k,seed in enumerate(seeds):
        r=slice(k*2,k*2+2)
        rows.append(dict(seed=seed,examples=[dict(i=t,current=s[r,t],visible=mask[2*k,t],trace=tr[r],pred=p[r]) for t,p,tr in samples],**score(loss[r])))
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(range(43200,43220)),default=lambda x:x.tolist(),allow_nan=False))
