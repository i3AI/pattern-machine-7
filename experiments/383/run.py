import numpy as np,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.live_v1 import Ridge,Live

def stream(seed,width):
    from pm7.belief_v1 import prototypes,reconcile
    null=False;policy=2;cache=[]
    rng=np.random.default_rng(seed);n=384*64
    e=np.linalg.qr(rng.normal(size=(12,3)))[0]
    s=np.cumprod(np.where(rng.random((n,2))<.025,-1,1),0)*rng.choice([-1,1],2)
    strength=np.repeat(np.clip((np.arange(384)-127)/32,0,2),64)
    if null:strength*=0
    from pm7.port_v1 import select,features
    sensor=rng.normal(size=(n,12//width))
    sensor*=np.sqrt(sensor.shape[1])/np.linalg.norm(sensor,axis=1)[:,None]
    x=rng.normal(size=(n,width));a=rng.normal(size=n)
    noise=rng.normal(0,.05,n)
    target=a[:,None]*s+rng.normal(0,.05,(n,2))
    from pm7.infer_v2 import Evidence
    from pm7.append_v1 import Append
    history=Evidence();previous=np.zeros(13)
    net=Live(12)
    random_action=rng.normal(size=x.shape)
    query=features(sensor,random_action)
    factors=np.column_stack([np.ones(n),s[:,0],strength*s[:,1]])
    qt=((query@e)*factors).sum(1)+rng.normal(0,.05,n)
    readers=[[Ridge(3),Ridge(3)] for _ in range(4)]
    logs=[];examples=[]
    for b in range(384):
        i=slice(64*b,64*b+64)
        cmd=x[i].copy()
        if b>=32 and policy:
            aim=unit.basis if unit.accepted>=0 else np.repeat(unit.first,2,1)
            if policy==3:aim=e[:,1:] if b>=128 else np.repeat(e[:,1:2],2,1)
            focus=select(sensor[i],cmd,aim)
            if policy==1:cmd=focus
            else:cmd.reshape(16,4,width)[:,2:]=focus.reshape(16,4,width)[:,2:]
        assert np.allclose((cmd**2).sum(1),(x[i]**2).sum(1))
        chosen=cmd;cmd=features(sensor[i],chosen)
        y=((cmd@e)*factors[i]).sum(1)+noise[i]
        avg=net.model.w.copy()
        base,_,_=net.observe(cmd,y)
        block=np.column_stack([cmd,y-base])
        window=np.vstack([previous,block])
        history.observe(window[:,:-1],window[:,-1])
        previous=block[-1];history.tail=block[-8:-1]
        if b==31:unit=Append(net)
        if b<32:
            cache.append(block);continue
        basis=unit.basis
        single=history.infer(unit.first)[0]
        both=history.infer(basis)[0]
        active=unit.accepted>=0
        code=both[1:] if active else np.column_stack([single[1:,0],np.zeros(64)])
        u=basis if active else unit.first
        if b%32==0:
            centers=prototypes(np.vstack(cache[-16:]),u)
        cache=(cache+[block])[-16:]
        assert centers.shape[1]==u.shape[1]
        exact=np.array([[-1],[1]]) if not active else np.array([[i,j*strength[64*b]] for i in [-1,1] for j in [-1,1]])
        z=cmd@u
        estimate,fresh,forecasts,prob,memoryless,prior=reconcile(z,y-base,centers)
        ref,_,ff,pp,_,pr=reconcile(z,y-base,exact)
        def pad(v):return np.pad(v,((0,0),(0,2-v.shape[1])))
        codes=[pad(estimate),pad(fresh),code,pad(ref)]
        pre=np.column_stack([(prior*forecasts).sum(1),forecasts.mean(1),np.sum(z*(both[:-1] if active else single[:-1]),1),(pr*ff).sum(1)])+base[:,None]
        out=[];inputs=[]
        for v,bank in zip(codes,readers):
            m=a[i,None]*np.column_stack([v,np.ones(64)])
            inputs.append(m)
            out.append(np.column_stack([m@r.w for r in bank]+[query[i]@avg+np.sum((query[i]@basis)*v,1)]))
        pred=np.stack(out,1)
        truth=np.column_stack([target[i],qt[i]])
        loss=(pred-truth[:,None])**2
        unit.assess(b,net,y-base,cmd,single[:-1],both[:-1])
        logs.append(np.column_stack([loss.mean(0),((pre-y[:,None])**2).mean(0)]))
        if b in (110,160,240,330,383):
            for k in (0,3,int(loss[:,0,0].argmax())):
                examples.append(dict(b=b,k=k,sensor=sensor[i][k],action=chosen[k],test=random_action[i][k],base=base[k],observed=y[k],codes=[v[k] for v in codes],cmd=a[i][k],pred=pred[k],truth=truth[k],loss=loss[k],centers=centers,forecasts=forecasts[k]+base[k],prob=prob[k],prior=prior[k],fresh=memoryless[k],pre=pre[k]))
        for m,bank in zip(inputs,readers):
            if b<128:bank[0].update(m,target[i,0])
            if 160<=b<320:bank[1].update(m,target[i,1])
    score=np.mean(logs[-64:],0);before=np.mean(logs[64:96],0)[:,0]
    def gates(j):
        a,b,q,_=score[j]
        return [before[j]<=.45,b<=.45,a<=1.25*before[j]+.03,q<=1.10*score[2,2]+.01,a<=.8*score[2,0]]
    return dict(score=score,before=before,log=logs,examples=examples,added=unit.accepted,gates=gates(0),ref=gates(3),beats=bool(np.all(score[0,[0,2]]<=.85*score[1,[0,2]])))
def run(seed):
    ports=[stream(seed,2),stream(seed+100000,4)]
    return dict(seed=seed,ports=ports,passes=all(all(p['gates']) for p in ports),beats=all(p['beats'] for p in ports),known=all(all(p['ref']) for p in ports))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(38300,38320)],default=lambda x:x.tolist(),allow_nan=False))
