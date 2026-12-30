import numpy as np,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.live_v1 import Ridge,Live

def stream(seed,null,policy,width):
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
    readers=[Ridge(3),Ridge(3)]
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
        if b<32:continue
        basis=unit.basis
        single=history.infer(unit.first)[0]
        both=history.infer(basis)[0]
        active=unit.accepted>=0
        code=both[1:] if active else np.column_stack([single[1:,0],np.zeros(64)])
        m=a[i,None]*np.column_stack([code,np.ones(64)])
        pred=np.column_stack([m@r.w for r in readers]+[query[i]@avg+np.sum((query[i]@basis)*code,1)])
        truth=np.column_stack([target[i],qt[i]])
        loss=(pred-truth)**2
        unit.assess(b,net,y-base,cmd,single[:-1],both[:-1])
        logs.append(loss.mean(0))
        if b in (110,160,240,330,383):
            for k in (0,3,int(loss[:,0].argmax())):
                examples.append(dict(b=b,k=k,x=cmd[k],sensor=sensor[i][k],action=chosen[k],test=random_action[i][k],base=base[k],observed=y[k],code=code[k],cmd=a[i][k],query=query[i][k],pred=pred[k],truth=truth[k],loss=loss[k]))
        if b<128:readers[0].update(m,target[i,0])
        if 160<=b<320:readers[1].update(m,target[i,1])
    return dict(score=np.mean(logs[-64:],0),before=np.mean(logs[64:96],0)[0],log=logs,examples=examples,added=unit.accepted,checks=unit.checks)

def port(seed,width):
    rows=[[stream(seed,h,k,width) for k in range(4)] for h in (False,True)]
    gates=[]
    for a,b in zip(*rows):
        assert np.allclose(a['log'][:96],b['log'][:96])
        f,n,q=a['score']
        gates.append([128<=a['added']<=255,b['added']==-1,f<=1.25*a['before']+.03,n<=.45,q<=1.1*rows[0][0]['score'][2]+.01])
    p,f,e,g=[a['score'] for a in rows[0]]
    return dict(rows=rows,gates=gates,passes=bool(all(gates[2])),beats=bool(e[0]<=.8*p[0] and e[1]<=.75*f[1]))
def run(seed):
    ports=[port(seed,2),port(seed+100000,4)]
    return dict(seed=seed,ports=ports,passes=all(p['passes'] for p in ports),beats=all(p['beats'] for p in ports))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(38200,38220)],default=lambda x:x.tolist(),allow_nan=False))
