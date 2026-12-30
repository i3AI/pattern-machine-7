import sys,json,numpy as np
from pathlib import Path
from copy import deepcopy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.hierarchy_v1 import Hierarchy
from pm7.live_v1 import Ridge

def world(seed):
    rng=np.random.default_rng(seed);n=128*64
    a=rng.choice([-1.,1.],n)
    state=rng.normal(size=(n,2))
    for i in range(1,n):
        state[i]=.94*state[i-1]+[.25*a[i-1]+.2*state[i,0],np.sqrt(1-.94**2)*state[i,1]]
    x=rng.normal(size=(n,4))
    x[:6144]*=np.sqrt(2)*(rng.integers(2,size=(6144,1))==np.arange(4)//2)
    assert np.all((x[:6144]!=0).sum(1)==2) and np.all(x[6144:]!=0)
    main=x@np.linalg.qr(rng.normal(size=(4,4)))[0]
    strength=.15+1.65*np.clip((np.arange(n)//64-63)/16,0,1)
    y=state[:,0,None]*main+(strength*state[:,1])[:,None]*(main@np.kron(np.eye(2),[[0,1],[-1,0]]))+rng.normal(0,.25,(n,4))
    cmd=[];obs=[]
    for z in np.column_stack([x,y]).T:
        u=rng.normal(size=(8*n,4))
        w=np.linalg.qr(rng.normal(size=(4,2)))[0]
        v=u@w[:,0]+np.repeat(z,8)*(u@w[:,1])+rng.normal(0,.05,len(u))
        cmd.append(u);obs.append(v[:,None])
    return np.array(cmd),np.array(obs),a,state

def run(seed):
    cmd,obs,a,state=world(seed)
    net=Hierarchy()
    readers=[[Ridge(k) for k in [4,4,4,18,2]] for _ in range(2)]
    logs=[];examples=[]
    for b in range(128):
        i=slice(b*512,(b+1)*512)
        def measure(model,learn):return model.observe(cmd[:,i],obs[:,i],learn)
        live,z,p,f=measure(net,True)
        if b==55:frozen=deepcopy(net)
        static,Z,P,F=measure(frozen,False) if b>55 else (live,z,p,f)
        if b<32:continue
        t=np.arange(64*b,64*b+63)
        design=[np.column_stack([np.ones(63),a[t],v[:-1]]) for v in [live[:,:2],live[:,2:4],static[:,:2],live[:,4:],live[:,:0]]]
        out=np.stack([np.column_stack([x@r.w for x,r in zip(design,bank)]) for bank in readers],1)
        y=state[t+1];loss=(out-y[:,:,None])**2
        logs.append(dict(b=b,score=loss.mean(0)))
        if b in [56,63,79,94,96,110,127]:
            for k in [0,int(loss[:,0,0].argmax()),int(loss[:,1,0].argmax())]:
                examples.append(dict(b=b,k=k,x=[u[k] for u in design],pred=out[k],truth=y[k],loss=loss[k],local=z[k],fixed=Z[k],upper=p[k],upperFixed=P[k],cmd=cmd[:,i][:,8*k:8*k+8],obs=obs[:,i][:,8*k:8*k+8,0],forecast=f[k],forecastFixed=F[k]))
        for j,practice in enumerate([32<=b<56,80<=b<96]):
            if practice:
                for r,x in zip(readers[j],design):r.update(x,y[:,j])
        if b==55:old=[r.w.copy() for r in readers[0]]
    assert all(np.array_equal(r.w,w) for r,w in zip(readers[0],old))
    assert net.upper.n==8192 and frozen.upper.n==3584
    scores=np.array([t['score'] for t in logs])
    early=scores[24:32,0].mean(0);late=scores[-32:].mean(0)
    gates=[late[0,0]<=1.25*early[0]+.05,*(late[:,0]<=.8*late[:,4]),*(late[:,0]<=1.25*late[:,3]+.05)]
    return dict(seed=seed,log=logs,examples=examples,old=old,early=early,late=late,gates=gates,passes=bool(all(gates)),beats=bool(late[0,0]<=.8*late[0,1] and late[1,0]<=.8*late[1,2]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(38600,38620)],default=lambda x:x.tolist(),allow_nan=False))
