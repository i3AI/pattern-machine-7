import numpy as np,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.live_v1 import Ridge,Live

def run(seed):
    rng=np.random.default_rng(seed);n=384*64
    e=np.linalg.qr(rng.normal(size=(12,3)))[0]
    s=np.cumprod(np.where(rng.random((n,2))<.025,-1,1),0)*rng.choice([-1,1],2)
    strength=np.repeat(np.clip((np.arange(384)-127)/32,0,2),64)
    x=rng.normal(size=(n,12));a=rng.normal(size=n)
    y=((x@e)*np.column_stack([np.ones(n),s[:,0],strength*s[:,1]])).sum(1)+rng.normal(0,.05,n)
    target=a[:,None]*s+rng.normal(0,.05,(n,2))
    from pm7.infer_v2 import Evidence
    from pm7.append_v1 import Append
    history=Evidence();previous=np.zeros(13)
    net=Live(12)
    readers=[[Ridge(k) for k in [3]*5] for j in range(2)]
    logs=[];examples=[]
    for b in range(224):
        i=slice(64*b,64*b+64)
        base,h,bases=net.observe(x[i],y[i])
        block=np.column_stack([x[i],y[i]-base])
        window=np.vstack([previous,block])
        history.observe(window[:,:-1],window[:,-1])
        previous=block[-1]
        history.tail=block[-8:-1]
        if b==31:unit=Append(net)
        if b<32:continue
        if b==128:prev=np.stack([row.w for row in readers[0][:3]])
        basis=unit.basis
        single=history.infer(unit.first)[0]
        both=history.infer(basis)[0]
        one=np.column_stack([single[1:,0],np.zeros(64)])
        active=unit.accepted>=0
        codes=[both[1:] if active else one,both[1:],one,history.infer(bases[0])[0][1:],both[1:] if b>=192 else one]
        unit.assess(b,net,y[i]-base,x[i],single[:-1],both[:-1])
        z=[a[i,None]*np.column_stack([v,np.ones(len(v))]) for v in codes]
        out=np.stack([np.stack([m@r.w for m,r in zip(z,bank)],1) for bank in readers],1)
        loss=(out-target[i,:,None])**2
        overlap=[((u.T@e[:,1:])**2).sum(0) for u in [basis,bases[0]]]
        logs.append(dict(b=b,score=loss.mean(0),overlap=overlap,strength=strength[b*64]))
        if b in (110,160,240,300,330,383):
            for k in [0,int(loss[:,0,0].argmax())]:
                examples.append(dict(b=b,k=k,active=active,design=history.x[k+1]@basis,residual=history.r[k+1],x=x[i][k],result=y[i][k],base=base[k],cmd=a[i][k],codes=[v[k] for v in codes],pred=out[k],loss=loss[k],truth=target[i][k]))
        for j,active in enumerate([b<128,160<=b<320]):
            if active:
                for m,r in zip(z,readers[j]):r.update(m,target[i,j])
    from pm7.probe_v1 import choose
    from copy import deepcopy
    before=np.mean([v['score'][0,0] for v in logs if 96<=v['b']<128])
    noise=y-((x@e)*np.column_stack([np.ones(n),s[:,0],strength*s[:,1]])).sum(1)
    query=rng.normal(size=x.shape)
    qt=((query@e)*np.column_stack([np.ones(n),s[:,0],strength*s[:,1]])).sum(1)+rng.normal(0,.05,n)
    u=unit.basis.copy()
    if unit.accepted<0:u[:,1]=np.linalg.qr(unit.first,mode='complete')[0][:,1]
    policies=[None,u,u@np.array([[1,1],[1,-1]])/np.sqrt(2),np.eye(12)[:,:2],e[:,1:]]
    frozen=net.model.w.copy()
    trials=[];traces=[]
    for direction in policies:
        sensors=Evidence();sensors.tail=block[-7:].copy()
        motors=[deepcopy(row[0]) for row in readers]
        assert np.array_equal(motors[0].w,prev[0])
        out=[];trace=[]
        for b in range(224,384):
            i=slice(b*64,b*64+64)
            cmd=choose(x[i],direction)
            assert np.allclose(np.linalg.norm(cmd,axis=1),np.linalg.norm(x[i],axis=1))
            measured=((cmd@e)*np.column_stack([np.ones(64),s[i,0],strength[i]*s[i,1]])).sum(1)+noise[i]
            if direction is None:assert np.allclose(measured,y[i])
            base=cmd@frozen
            sensors.observe(cmd,measured-base)
            code=sensors.infer(u if unit.accepted>=0 else unit.first)[0]
            if code.shape[1]==1:code=np.column_stack([code,np.zeros(64)])
            m=a[i,None]*np.column_stack([code,np.ones(64)])
            qhat=query[i]@frozen+np.sum((query[i]@u)*code,1)
            pred=np.column_stack([m@v.w for v in motors]+[qhat])
            truth=np.column_stack([target[i],qt[i]])
            out.append(pred)
            trace.append(dict(b=b,score=((pred-truth)**2).mean(0),energy=np.sum(cmd**2)))
            if b<320:motors[1].update(m,target[i,1])
        trials.append(np.vstack(out)[-4096:]);traces.append(trace)
    pred=np.stack(trials,1)
    truth=np.column_stack([target[-4096:],qt[-4096:]])
    loss=(pred-truth[:,None])**2
    v=loss.mean(0)
    def example(k):
        t=n-4096+int(k)
        commands=np.stack([choose(x[t-7:t+1],d if t%2 else (None if d is None else d[:,::-1])) for d in policies])
        measured=(commands@e*np.column_stack([np.ones(8),s[t-7:t+1,0],strength[t-7:t+1]*s[t-7:t+1,1]])).sum(2)+noise[t-7:t+1]
        return dict(t=t,cmd=a[t],query=query[t],commands=commands,base=commands@frozen,measured=measured,pred=pred[k],truth=truth[k],loss=loss[k])
    gates=[v[1,0]<=1.25*before+.03,v[1,1]<=.45,v[1,0]<=.8*v[0,0],v[1,2]<=1.10*v[0,2]+.01]
    return dict(seed=seed,added=unit.accepted,before=before,score=v,traces=traces,examples=[example(i) for i in [0,255,1000,4095,loss[:,1,0].argmax()]],gates=gates,passes=bool(all(gates)),beats=bool(np.all(v[1,[0,2]]<=.8*v[3,[0,2]])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(38000,38020)],default=lambda x:x.tolist(),allow_nan=False))
