from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.phase_v1 import Phase
from pm7.conditional_v1 import Reader,bind,traces
from pm7.restore_v1 import origins,delays

def circle(x):return np.stack([np.cos(x),np.sin(x)],-1)
def world(seed):
    g=np.random.default_rng(seed)
    d=(-1)**(seed%2)*np.repeat([1,-1,1,-1],[10240,6144,2048,2048])
    n=len(d)
    delta=g.normal(size=(n,4))
    delta[:,:2]+=d[:,None]*[.8,-1.1]
    delta[:,2:]=delta[:,2:]*.035+g.normal(0,.38,(n,1))+d[:,None]*[.245,.175]
    a,b,u,v=(g.uniform(0,2*np.pi,4)+delta.cumsum(0)).T
    x=circle(np.stack([a+u,a,b+v,b],1)).reshape(n,8)@np.linalg.qr(g.normal(size=(8,8)))[0]+g.normal(0,.025,(n,8))
    y=d[:,None]*circle(u-v)+g.normal(0,.05,(n,2))
    return x,y,d

def run(seed):
    x,y,d=world(seed)
    lo=Phase(x[:4096],4)
    hi=Phase(lo.read(x[:4096]),2)
    models=[Reader() for _ in range(5)]
    probe=Reader()
    err=np.zeros((3,2,6,2));count=np.zeros((3,2));acc=np.zeros(2)
    examples=[]
    for b in range(64):
        start=4096+256*b
        ix=start+origins
        j=int(d[start]<0)
        assert d[start+255]==d[start] and ix[-1]+22==start+255
        state=hi.read(lo.read(x[ix]))
        a,s=[m[origins-63] for m in traces(x[start:start+256])]
        if b in (48,56):
            rev,still=traces(x[ix[0]-63:ix[0]+1][::-1])
            assert np.allclose(rev,-a[0]) and np.allclose(still,s[0])
            acc[j]=(np.sign(probe.predict(np.column_stack([a,np.ones(len(a))]))[:,0])==d[ix]).mean()
        z=[bind(state,a),bind(state,s),bind(state,np.empty((len(a),0))),bind(x[ix],a),bind(state,d[ix,None])]
        p=np.stack([m.predict(v) for m,v in zip(models,z)]+[models[0].predict(bind(state,-a))],1).reshape(len(ix),6,2,2)
        target=y[ix[:,None]+delays]
        loss=((p-target[:,None])**2).sum(-1)
        stage=0 if b in (*range(20,24),*range(44,48)) else 1 if b in (48,56) else 2 if b in (*range(52,56),*range(60,64)) else None
        if stage is not None:
            err[stage,j]+=loss.mean(0)
            count[stage,j]+=1
            if stage==1:
                for k in (0,loss[:,0].mean(1).argmax()):
                    examples.append(dict(domain=j,t=ix[k],history=x[ix[k]-63:ix[k]+1],high=state[k],dynamic=a[k],static=s[k],pred=p[k],truth=target[k],loss=loss[k]))
        if b<48:probe.update(np.column_stack([a,np.ones(len(a))]),d[ix,None])
        for m,v in zip(models,z):m.update(v,target.reshape(len(ix),4))
    assert np.array_equal(count,[[4,4],[1,1],[4,4]]) and models[0].n==10880
    err/=count[:,:,None,None]
    r,s,h,w,k,f=err[1].mean(-1).T
    gates=np.array([r<=1.25*k+.02,r<=1.3*err[0,:,0].mean(1)+.02,r<=.5*s,r<=.5*h,r<=.5*w,r<=.5*f,k<.25])
    return dict(seed=seed,error=err,examples=examples,probe=acc,gates=gates,passes=bool(gates.all()),adequate=bool(gates[-1].all()),reversal=bool(gates[-2].all()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(34700,34720)],default=lambda x:x.tolist(),allow_nan=False))
