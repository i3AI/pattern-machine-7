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
    r=np.random.default_rng([739,k,1]);x=r.normal(size=(512,8,12))
    c=r.integers(4,48,512);w=r.uniform(2,8,512)
    g=r.normal(size=(512,6));g/=np.linalg.norm(g,axis=1,keepdims=True)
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
def run(k):
    net,u,_,_,log=practice(k)
    np.save(here/f'practice{k}.npy',log.astype(np.uint8))
    h,f,a,c,b,x,noise=stream(k);e=effect(x,u);p=np.hstack(codes(net,x)[0])
    xx,g,t=menus(k);q=np.concatenate(codes(net,xx)[0],-1);q-=q.mean(1,keepdims=True)
    scores=[];data=[]
    for z in [h,f]:
        y=generate(e,a,c,b,h,z,noise)
        m=Memory(p[:2048],y[:2048])
        for n in range(2048,5121,256):
            shape=h if n<=4096 else z
            w=m.read(p[n-431:n],y[n-431:n],shape)
            if n not in (4096,4352,4608,5120):continue
            true=response(effect(xx,u),a if n==4096 else c,b,shape);true-=true.mean(1,keepdims=True)
            pred=np.einsum('nai,mijk->nmajk',q,w,optimize=True)
            curve=np.einsum('nmajk,nk->nmaj',pred,g)
            tc=np.einsum('najk,nk->naj',true,g)
            out=np.einsum('nmaj,nj->nma',curve,t);val=np.einsum('naj,nj->na',tc,t)
            pick=out.argmax(2);reg=val.max(1)[:,None]-np.take_along_axis(val,pick,1)
            scores.extend([reg,((pred-true[:,None])**2).mean((2,3,4))])
            def ex(j):return dict(j=int(j),x=xx[j],g=g[j],t=t[j],val=val[j],out=out[j],pick=pick[j],loss=reg[j],target=tc[j],curve=curve[j])
            data.append([ex(0),ex(reg[:,0].argmax())])
    scores=np.stack(scores);cost=scores.mean(1)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1],basis=m.basis.T),scores
def stats(a):
    idx=np.random.default_rng([739,1]).integers(0,12,(50000,12))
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
