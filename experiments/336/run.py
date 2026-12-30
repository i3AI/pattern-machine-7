from pathlib import Path
import sys,json,numpy as np,copy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.compose_v1 import Compose,Factors
from pm7.router_v1 import Router

def data(seed):
    g=np.random.default_rng(seed)
    pair=np.r_[np.tile(np.repeat([0,1,2],4096),4),np.full(8192,3),np.repeat([0,1,2],2048)]
    n=len(pair)
    assert not np.any(pair[:49152]==3)
    cues=g.choice([-1,1],(2,n,2))
    z=g.normal(size=(2,n,8))
    sign=1-2*(pair%2)
    for t in range(1,n):
        z[:,t,:2]=.97*np.array([[1],[sign[t]]])*z[:,t-1,1::-1]*[-1,1]+np.sqrt(1-.97**2)*z[:,t,:2]
    z[:,:,2:4]=.12*cues
    z[:,:,4:]*=np.linspace(.4,1.1,4)
    frame=np.linalg.qr(g.normal(size=(3,8,8)))[0]
    x=z@frame[[0,2]]
    x[0,pair>=2]=z[0,pair>=2]@frame[1]
    E=cues.prod(0)*sign[:,None]
    a=g.choice([-1,1],n)
    lag=g.permutation([5,13])
    G=g.choice([-1,1],size=(n,2)).astype(float)
    for j,h in enumerate(lag):
        G[h:,j]=a[:-h]*E[:-h,j]
        assert np.array_equal(G[h:,j]*a[:-h],E[:-h,j])
    G+=g.normal(0,.1,G.shape)
    U=g.normal(size=(n,2))
    return x,pair,E,a,G,U/np.linalg.norm(U,axis=1,keepdims=True),lag
def assignments(x):
    slots=[]
    for z in x:
        router=Router(True)
        slots.append(np.concatenate([router.choose(np.stack([z[t:t+64]]*2),t)[0] for t in range(0,len(z),64)]))
    return 2*slots[0]+slots[1]
def check(Q):
    g=np.random.default_rng(12)
    x=g.normal(size=(2,64,8));s=g.normal(size=x.shape);y=g.normal(size=(64,32))
    a=Compose(Q,'shared');a.prepare();b=Factors(Q,'adaptive')
    for _ in range(3):
        a.update(x,np.zeros(64,int),s,y);b.step(x,s,y)
        a.bind(x,0)
        assert all(np.allclose(p,q) for p,q in zip(a.unit.p,b.p))
    assert a.w[0][1].t==0 and a.b[0].t==3
def run(seed):
    x,pair,E,a,G,U,lag=data(seed)
    detected=assignments(x)
    Q=np.linalg.qr(np.random.default_rng([seed,330]).normal(size=(2,8,6)))[0]
    if seed==33600:
        check(Q)
        y=x[:,:49216].copy();y[:,49160:]*=-1
        assert np.array_equal(assignments(y)[:49160],detected[:49160])
    modes=['shared','true','whole','dense']
    models=[Compose(Q,m) for m in modes]
    labels=[detected,pair,detected,detected]
    saved=[];stats=[];frozen=[]
    visits=[(j*4096+2032,j*4096+4080) for j in range(9,12)]+[(49152,49216),(55280,57328)]+[(57344+j*2048,57408+j*2048) for j in range(3)]
    def evaluate(nets,ix):
        entries=[m.read(x[:,ix],label[ix]) for m,label in zip(nets,labels)]
        z,s,p=[np.stack(v) for v in zip(*entries)]
        choice=np.where((p*U[ix]).sum(-1)>=0,1,-1)
        val=(U[ix]*E[ix]).sum(1)
        loss=abs(val)-val*choice
        err=((s-x[:,ix+1])**2).mean((1,3))
        def record(j):
            t=ix[j]
            return dict(t=t,x=x[:,t],pair=pair[t],label=detected[t],truth=E[t],actual=x[:,t+1],goal=U[t],pred=p[:,j],msg=z[:,:,j],near=s[:,:,j],choice=choice[:,j],loss=loss[:,j])
        return np.stack((loss,err),2),record
    pre=0
    for t in range(0,len(pair),64):
        for m,label in zip(models,labels):
            m.prepare()
            if t>=128:
                ix=np.arange(t-80,t-16)
                assert ix[-1]+16<t
                y=(a[ix,None,None]*G[ix[:,None]+np.arange(1,17)]).reshape(-1,32)
                m.update(x[:,ix],label[ix],x[:,ix+1],y)
        if t==49152:
            pre=models[2].b[3].t
            assert models[1].b[0].t>0
            frozen,record=evaluate(copy.deepcopy(models),np.arange(t,t+2048))
            saved=[record(0),record(frozen[0,:,0].argmax()),record((frozen[2,:,0]-frozen[0,:,0]).argmax())]
        ix=np.arange(t,t+64)
        if any(t<b and t+64>start for start,b in visits):
            v,record=evaluate(models,ix)
            if t==49152:assert np.allclose(v,frozen[:,:64])
            stats.append((ix,v))
            if t in [38912,43008,47104,55360,57344,59392,61440]:saved.append(record(0))
        for m,label in zip(models,labels):m.observe(x[:,ix],label[ix])
    ids=np.concatenate([i for i,v in stats])
    values=np.concatenate([v for i,v in stats],1)
    windows=np.stack([values[:,(ids>=lo)&(ids<hi)].mean(1) for lo,hi in visits])
    fr=frozen.mean(1)
    loss=windows[:,:,0]
    gates=np.stack([fr[:,0]<=.12,fr[:,0]<=.5*fr[2,0],loss[3]<=.20,loss[4]<=.12,loss[:3].max(0)<=.20,loss[5:].max(0)<=.20,fr[:,1]<=1.1*fr[1,1]+.005],1)
    return dict(seed=seed,lag=lag,pre=pre,false=int((detected[:49152]==3).sum()),accuracy=(pair==detected).mean(),held=(detected[49152:51200]==3).mean(),windows=windows,frozen=fr,passes=gates.all(1),gates=gates,advantage=bool(fr[0,0]+.05<=fr[3,0]),examples=saved)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(33600,33620)],default=lambda x:x.tolist(),allow_nan=False))
