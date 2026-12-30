from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.phase_v1 import Phase,expand,fit

def circle(t):return np.stack([np.cos(t),np.sin(t)],-1)
def data(seed):
    g=np.random.default_rng(seed)
    n=20480
    d=g.normal(size=(n,4))
    d[:16384,:2]+=[.8,-1.1];d[16384:,:2]+=[-.45,1.35]
    common=g.normal(0,.38,n)+np.where(np.arange(n)<16384,.21,-.35)
    d[:,2:]=.035*d[:,2:]+[.035,-.035]+common[:,None]
    a,b,u,v=(g.uniform(0,2*np.pi,4)+d.cumsum(0)).T
    clean=circle(np.stack([a+u,a,b+v,b],1)).reshape(n,8)
    rot=np.linalg.qr(g.normal(size=(8,8)))[0]
    x=clean@rot+g.normal(0,.025,clean.shape)
    def formula(z):
        h=z[:,::2]+1j*z[:,1::2]
        prod=h[:,0]*h[:,1].conj()*h[:,2].conj()*h[:,3]
        prod/=abs(prod)
        return np.column_stack((prod.real,prod.imag))
    assert np.allclose(formula(clean),circle(u-v))
    return x,formula(x@rot.T),circle(u-v),np.column_stack([circle(u),circle(v)])
def run(seed):
    x,formula,target,mid=data(seed)
    check=seed==33900
    def unit(x,r,deg=2,var=False,start=0,end=8192):
        model=Phase(x[start:end],r,deg,var,check)
        return model,model.read(x)
    lo,h=unit(x,4,end=4096)
    hi,z=unit(h,2,start=4096)
    _,single=unit(x,2)
    _,flat=unit(x,2,4)
    _,pc=unit(x,4,var=True,end=4096)
    _,variance=unit(pc,2,var=True,start=4096)
    cum=np.vstack((np.zeros((1,8)),x.cumsum(0)))
    pool=(cum[1:]-cum[np.maximum(0,np.arange(len(x))-7)])/np.minimum(8,np.arange(len(x))+1)[:,None]
    _,avg=unit(pool,2)
    states=[z,single,flat,variance,avg,formula]
    if check:
        assert np.allclose(z[:8192],hi.read(lo.read(x[:8192])))
        assert np.allclose(pool[5000],x[4993:5001].mean(0))
    def affine(t):return np.column_stack((t,np.ones(len(t))))
    def energy(a):return np.mean(np.sum(a*a,axis=-1))
    train=np.arange(8208,12272)
    def probe(state,y):
        f=affine(state)
        return f@fit(f[train],y[train])
    y=np.concatenate([np.roll(target,-k,axis=0) for k in (-16,0,16)],1)
    pred=np.stack([probe(s,y) for s in states],1).reshape(len(x),6,3,2)
    midpred=probe(h,mid)
    future=np.roll(z,-1,axis=0)
    small=probe(z,future)
    rich=probe(np.column_stack([z,expand(h)]),future)
    periods=[];examples=[]
    for start in (12304,16400):
        ix=np.arange(start,start+4064)
        truth=y[ix].reshape(-1,3,2)
        assert np.allclose(truth[:,0],target[ix-16]) and np.allclose(truth[:,2],target[ix+16])
        loss=((pred[ix]-truth[:,None])**2).sum(3)
        def rel(a):return energy(a[ix+1]-a[ix])/energy(a[ix]-a[ix].mean(0))
        den=energy(future[ix]-future[ix].mean(0))
        closure=(energy(small[ix]-future[ix])-energy(rich[ix]-future[ix]))/den
        trans=[energy(z[ix]@hi.forward-z[ix+1])/den,energy(z[ix]@hi.reverse-z[ix-1])/den]
        periods.append(dict(error=loss.mean(0),change=[rel(a) for a in [x,h,z]],closure=closure,transition=trans,lower=energy(midpred[ix]-mid[ix])))
        for j in [0,loss[:,0,2].argmax(),(loss[:,1,2]-loss[:,0,2]).argmax()]:
            i=ix[j]
            examples.append(dict(t=i,x=x[i],pool=pool[i],mid=h[i],pc=pc[i],states=[s[i] for s in states],pred=pred[i],actual=truth[j],loss=loss[j],lower=midpred[i],pair=mid[i],
               simple=small[i],rich=rich[i],forward=z[i]@hi.forward,reverse=z[i]@hi.reverse,before=z[i-1],after=z[i+1]))
    gates=[];cost=[]
    for p in periods:
        e=p['error'];a,b,c=p['change']
        gates.append([e[0,1]<=.1,max(e[0,0],e[0,2])<=.2,p['closure']<=.03,a>b>c,e[0,2]<=.5*min(e[[1,3,4],2])])
        cost.append(e[0,2]<=e[2,2]+.05)
    dims=[expand(x[:1],k).shape[1] for k in (2,4)]+[expand(h[:1]).shape[1]]
    return dict(seed=seed,periods=periods,gates=gates,passes=bool(np.all(gates)),efficient=bool(all(cost) and dims[1]**2>=10*(dims[0]**2+dims[2]**2)),dims=dims,examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(33900,33920)],default=lambda x:x.tolist(),allow_nan=False))
