import numpy as np,sys,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.continuity_v1 import Continuous
from pm7.phase_v1 import fit
data=runpy.run_path(str(here.parent/'339/run.py'))['data']
def rotate(x,seed):
    basis=np.linalg.qr(np.random.default_rng([seed,340]).normal(size=(8,8)))[0]
    angles=(np.arange(len(x))-8192).clip(0)/(len(x)-8193)*np.pi/2
    phase=angles[:,None]*np.array([1,-.7,.55,-.35])
    y=x@basis
    z=(y[:,::2]+1j*y[:,1::2])*np.exp(1j*phase)
    out=np.stack([z.real,z.imag],2).reshape(len(x),8)@basis.T
    assert np.allclose(np.linalg.norm(x,axis=1),np.linalg.norm(out,axis=1))
    out[:8193]=x[:8193]
    return out
def affine(x):return np.column_stack([x,np.ones(len(x))])
def process(x,target,stop=20480):
    nets=[Continuous(m) for m in ('raw','align','replay')]
    fixed=[];forecasts=[];states=[]
    for t in range(1024,stop,512):
        for net in nets[:3]:net.update(x[max(0,t-2048):t])
        if t==8192:
            nets.append(nets[1].freeze())
            ix=np.arange(6160,8176)
            assert ix[-1]+16<t
            fixed=[fit(affine(m.encode(x[ix])),target[ix+16]) for m in nets]
        if t>=8192:
            ix=np.arange(t-1040,t-16)
            assert ix[-1]+16<t
            fresh=[fit(affine(m.encode(x[ix])),target[ix+16]) for m in nets]
        z=[m.emit(x[t:t+512]) for m in nets]
        if t>=8192:
            states.append(np.stack(z,1))
            forecasts.append(np.stack([np.stack([affine(a)@b,affine(a)@c],1) for a,b,c in zip(z,fixed,fresh)],1))
    return np.concatenate(states),np.concatenate(forecasts)
def measure(x,target,seed):
    z,p=process(x,target)
    if seed==34000:
        X=x.copy();T=target.copy()
        X[9311:]*=-1;T[9311:]*=-1
        u,v=process(X,T,9728)
        assert np.array_equal(z[:1119],u[:1119]) and np.array_equal(p[:1119],v[:1119])
    theta=16*.07
    ref=target@np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])*np.exp(-16*.035**2)
    windows=[];examples=[];reference=[]
    for b in (8208,12304,16400):
        ix=np.arange(b,b+4064)
        actual=target[ix+16]
        loss=((p[ix-8192]-actual[:,None,None])**2).sum(-1)
        windows.append(loss.mean(0))
        reference.append(((ref[ix]-actual)**2).sum(1).mean())
        for j in (0,loss[:,1,0].argmax(),(loss[:,3,0]-loss[:,1,0]).argmax()):
            t=ix[j];k=t-8192
            examples.append(dict(t=t,x=x[t],state=z[k],forecast=p[k],truth=actual[j],current=target[t],reference=ref[t],loss=loss[j]))
    return dict(windows=windows,reference=reference,examples=examples),p
def run(seed):
    x,_,target,_=data(seed)
    a,p=measure(x,target,seed)
    b,q=measure(rotate(x,seed),target,seed)
    assert np.array_equal(p[0],q[0])
    w=np.array([a['windows'],b['windows']])
    gates=(w[:,:,:,0]<=.2)&(w[:,:,:,0]<=w[:,:,:,1]+.08)
    return dict(seed=seed,stable=a,moving=b,passes=gates.all((0,1)),gates=gates,benefit=w[1,2,:,0]+.1<=w[1,2,3,0])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(34000,34020)],default=lambda x:x.tolist(),allow_nan=False))
