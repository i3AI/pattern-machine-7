import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r727.unit import Unit
def feat(x,u):return (abs(x@u)-np.sqrt(2/np.pi))/np.sqrt(1-2/np.pi)
from pm7.integrated.r728.unit import Memory
from pm7.integrated.r729.unit import Recognizer
def world(k):
    r=np.random.default_rng([728,k]);b=np.linalg.qr(r.normal(size=(12,12)))[0]
    u=[b[:,:4],b[:,4:8],np.roll(b[:,4:8],1,axis=1)]
    m=np.linalg.qr(r.normal(size=(6,4)))[0].T
    w=[np.vstack([r.normal(size=(12,8))/np.sqrt(12),np.zeros(8)]) for _ in range(3)]
    h=[np.vstack([r.normal(size=(8,6))/np.sqrt(8),np.zeros(6)]) for _ in range(3)]
    lengths=np.r_[r.integers(224,272,3),r.integers(48,80,3)]
    lengths[-1]+=(-sum(lengths))%8
    visits=np.repeat(np.arange(6),lengths);ids=np.array([0,1,2,1,0,2])[visits]
    q=np.random.default_rng([728,k,1]);x=q.normal(size=(len(ids),8,12));g=q.normal(size=(len(ids),6))
    return r,u,m,w,h,visits,ids,x,g/np.linalg.norm(g,axis=1,keepdims=True)
from pm7.integrated.r730.unit import Agent,forecast
def offers(r):
    a=r.normal(size=(8,256,4,12));g=r.normal(size=(8,256,6));g/=np.linalg.norm(g,axis=-1,keepdims=True)
    return a,g,.15*r.normal(size=(8,256,6)),r.random((8,16,16)).argsort(2),r.integers(4,size=(8,256))
from pm7.integrated.r734.unit import Reader,codes
def practice(k):
    _,u,m,w,h,v,ids,_,_=world(k)
    ag=Agent(w,h,0);r=np.random.default_rng([730,k]);slots=[];log=[]
    for t in range(0,len(v),8):
        x,g,noise,perm,_=offers(r)
        p=ag.predict(x);a=(p*g[:,:,None]).sum(-1).argmax(2)
        raw=x[np.arange(8)[:,None],np.arange(256),a]
        y=np.stack([feat(b,u[i])@m for b,i in zip(raw,ids[t:t+8])])+noise
        z=np.take_along_axis(y.reshape(8,16,16,6),perm[...,None],axis=2)
        slots.extend([ag.train(raw.reshape(8,16,16,12),z)]*8);log.append(a)
    return ag,u,m,[int(np.bincount(np.array(slots)[v==j]).argmax()) for j in range(2)],np.vstack(log)
from pm7.integrated.r739.unit import Memory
def unit(a):return a/np.linalg.norm(a,axis=0,keepdims=True)
def stream(k):
    r=np.random.default_rng([739,k])
    def shapes():
        t=np.arange(48)[:,None]-r.integers(1,21,5)
        return unit((t>=0)*np.exp(-t/r.uniform(8,30,5))*np.cos(t*r.uniform(.08,1.25,5)+r.uniform(0,2*np.pi,5)))
    return shapes(),shapes(),unit(r.normal(size=(8,5))),unit(r.normal(size=(8,5))),unit(r.normal(size=(6,5))),r.normal(size=(5120,12)),.15*r.normal(size=(5120,6))
def effect(x,u):return np.concatenate([feat(x,i) for i in u[:2]],-1)
def menus(k):
    r=np.random.default_rng([740,k]);x=r.normal(size=(1024,8,12))
    c=r.integers(4,48,1024);w=r.uniform(2,8,1024)
    g=r.normal(size=(1024,6));g/=np.linalg.norm(g,axis=1,keepdims=True)
    t=np.exp(-.5*((np.arange(48)-c[:,None])/w[:,None])**2);t/=t.sum(1,keepdims=True)
    return x,g,t
def response(e,a,b,h):return np.einsum('...j,ij,kj->...ik',e@a,h,b)
def generate(e,a,c,b,h,f,noise):
    y=noise.copy()
    for start,end,w,z in [(0,4096,a,h),(4096,5120,c,f)]:
        v=e[start:end]@w
        for j in range(5):
            t=np.convolve(v[:,j],z[:,j])[:len(y)-start]
            y[start:start+len(t)]+=t[:,None]*b[:,j]
    return y
from pm7.integrated.r740.unit import update,predict,weight
def run(k):
    net,u,_,_,log=practice(k)
    np.save(here/f'practice{k}.npy',log.astype(np.uint8))
    h,f,a,c,b,x,noise=stream(k);e=effect(x,u)
    prefix=np.hstack(codes(net,x[:4096])[0])
    xx,g,t=menus(k);raw=np.concatenate(codes(net,xx)[0],-1);q=raw-raw.mean(1,keepdims=True)
    scores=[];data=[];logs=[]
    for mode,z in enumerate([h,f]):
        y=generate(e,a,c*0,b,h,z,noise);p=np.vstack([prefix,np.zeros((1024,18))])
        m=Memory(p[:2048],y[:2048]);weights=[];totals=[];actions=[]
        true=response(effect(xx,u),c,b,z);true-=true.mean(1,keepdims=True)
        tc=np.einsum('najk,nk->naj',true,g);val=np.einsum('naj,nj->na',tc,t)
        curves=[];errors=[]
        for n in range(3968,5120,128):
            w,offset,direct=update(p[n-431:n],y[n-431:n],m.basis)
            if n>=4096:
                alpha=weight(totals[-1],y[n-128:n]);weights.append(alpha)
                bank=np.stack([alpha*w[0]+(1-alpha)*w[1],*w,w.mean(0),direct,w[mode]])
                sl=slice(n-4096,n-4096+128)
                pred=np.einsum('nai,mijk->nmajk',q[sl],bank,optimize=True)
                curve=np.einsum('nmajk,nk->nmaj',pred,g[sl]);curves.append(curve)
                errors.append(((pred-true[sl,None])**2).mean((2,3,4)))
                pick=np.einsum('naj,nj->na',curve[:,0],t[sl]).argmax(1);actions.extend(pick)
                p[n:n+128]=raw[sl][np.arange(128),pick]
                change=response(effect(xx[sl][np.arange(128),pick],u),c,b,z)
            totals.append(predict(p[np.arange(n,n+128)[:,None]-np.arange(48)],w,offset))
            if n>=4096:
                for l in range(48):y[n+l:n+128+l]+=change[:min(128,len(y)-n-l),l]
        curve=np.vstack(curves);out=np.einsum('nmaj,nj->nma',curve,t)
        pick=out.argmax(2);reg=val.max(1)[:,None]-np.take_along_axis(val,pick,1)
        assert np.array_equal(actions,pick[:,0])
        logs.append(dict(weights=weights,actions=actions,totals=totals,y=y[3968:]))
        def ex(j):return dict(j=int(j),x=xx[j],g=g[j],t=t[j],val=val[j],out=out[j],pick=pick[j],loss=reg[j],target=tc[j],curve=curve[j])
        for l in [0,512]:
            scores.extend([reg[l:l+512],np.vstack(errors)[l:l+512]])
            data.append([ex(l),ex(l+reg[l:l+512,0].argmax())])
    scores=np.stack(scores);cost=scores.mean(1)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,3],logs=logs),scores
def stats(a):
    idx=np.random.default_rng([740,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
