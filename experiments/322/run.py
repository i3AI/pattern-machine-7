from pathlib import Path
import numpy as np,sys,json,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.horizons_v1 import Horizon,Ridge,features
base=runpy.run_path(str(here.parent/'296/run.py'))
def data(seed):
    draws=[base['generate'](seed+100000*i)[0][:,off:off+1024] for i,off in enumerate([13,27,41,55])]
    p=np.random.default_rng([seed,322]).permutation(8)
    return np.stack([np.concatenate([d[(j+i)%3] for i,d in enumerate(draws)])[:,p] for j in range(3)])
def process(z,check=False):
    n,T,c=z.shape
    fast,slow,raw=[Horizon(n) for _ in range(3)]
    flat=Ridge(n,33,8);zero=np.zeros((n,c));out=[]
    for t in range(T-4):
        x=z[:,t]
        m,w=fast.step(x,x)
        if t%4:continue
        prev=z[:,t-1] if t else zero
        history=[z[:,t-i] if t>=i else zero for i in (0,1,4,5)]
        upper,u=slow.step(m,x)
        control,_=raw.step(x,x)
        direct=flat.advance(features(*history),x)
        roll=fast.rollout(x,prev,4)
        if check and t==256:
            X=np.array([np.r_[z[0,i],z[0,i-1] if i else zero[0],1] for i in range(t)])
            assert np.allclose(fast.wide.weights[0],np.linalg.solve(X.T@X+np.eye(17),X.T@z[0,1:t+1]))
            X=np.array([np.r_[a[0,0],out[i-1][0,0] if i else zero[0],1] for i,a in enumerate(out)])
            assert np.allclose(slow.wide.weights[0],np.linalg.solve(X.T@X+np.eye(17),X.T@z[0,4:t+1:4]))
        out.append(np.stack((m,*fast.parts.transpose(1,0,2),x,upper,control,direct,roll,x,w,u,*slow.parts.transpose(1,0,2),*raw.parts.transpose(1,0,2)),1))
    return np.stack(out,axis=1)

def run():
    seeds=range(32200,32220)
    z=np.concatenate([data(s) for s in seeds])
    f=process(z,True)
    alt=z[:1,:521].copy();alt[:,513:]*=-1
    assert np.allclose(f[:1,:129],process(alt)[:,:129])
    assert np.allclose(f[:1,:129,:,::-1],process(z[:1,:521,::-1])[:,:129])
    origins=np.arange(0,4092,4)
    assert len(origins)==f.shape[1]
    goals=np.repeat(np.stack([np.random.default_rng([s,322,1]).normal(size=(len(origins),8)) for s in seeds]),3,axis=0)
    goals/=np.linalg.norm(goals,axis=-1,keepdims=True)
    near=z[:,origins+1];far=z[:,origins+4]
    mse1=((f[:,:,:4]-near[:,:,None])**2).mean(-1)
    mse4=((f[:,:,4:9]-far[:,:,None])**2).mean(-1)
    advantage=((far-near)*goals).sum(2)
    choose=((f[:,:,4:9]-f[:,:,:1])*goals[:,:,None]).sum(3)>0
    choose[:,:,-1]=False
    regret=np.maximum(advantage,0)[:,:,None]-choose*advantage[:,:,None]
    rows=[]
    for j in range(len(z)):
        if j%3==0:rows.append(dict(seed=seeds[j//3]))
        visits=[];examples=[]
        for i in range(4):
            lo,hi=(513,1024) if i<3 else (5,256)
            ix=np.flatnonzero((origins+5>=i*1024+lo)&(origins+5<=i*1024+hi))
            assert len(ix)==(128 if i<3 else 63)
            visits.append(dict(near=mse1[j,ix].mean(0),far=mse4[j,ix].mean(0),regret=regret[j,ix].mean(0),weights=f[j,ix,9:11].mean((0,2))))
            for k in [ix[0],ix[regret[j,ix,0].argmax()]]:
                t=origins[k]
                examples.append(dict(tick=t+1,x=z[j,t-5:t+1] if t>=5 else z[j,:t+1],prior=f[j,k-1,0],pred=f[j,k],near=near[j,k],far=far[j,k],goal=goals[j,k],choice=choose[j,k],regret=regret[j,k]))
        a,b=[np.stack([v[key] for v in visits]) for key in ['far','regret']]
        avg=a.mean(0);cost=b.mean(0)
        portable=all(a[:,0]<=1.2*a[:,2]+.002) and all(b[:,0]<=1.2*b[:,2]+.002) and avg[0]<=.9*min(avg[3:5])
        better=avg[0]<=.9*min(avg[1:3]) and cost[0]<=.9*min(cost[1:3])
        rows[-1][base['worlds'][j%3]]=dict(visits=visits,examples=examples,portable=portable,better=better)
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
