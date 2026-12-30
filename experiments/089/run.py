from pathlib import Path
import numpy as np,json,importlib.util
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'081/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
T=12288
def streams(seed):
    rng=np.random.default_rng(seed)
    words=rng.choice(32,2,replace=False);h=rng.integers(32);x=[]
    for u in rng.random(T+4):
        v=int(u<(.9 if h in words else .5));h=(2*h+v)%32;x.append(v)
    yield 'word',np.array(x),2
    yield 'grid',(m.stream(rng,32,T+4,'agree')[:,0,0]>0).astype(int),2
    gap=rng.choice([4,6,8,10]);phase=(np.arange(T+4)+rng.integers(24))%24
    yield 'track',rng.permutation(6)[2*(phase==0)+4*(phase==gap)+rng.integers(2,size=T+4)],6
    yield 'noise',rng.integers(2,size=T+4),2
def unit(x,y,k,delay,lengths):
    # Evaluate all causal prefixes together. The latest permitted training origin is t-delay.
    p=np.full((T,k),1/k);ids=np.zeros(T,int);out={};size=0
    labels=np.eye(k,dtype=int)[y]
    for n in range(max(lengths)+1):
        if n:
            a=np.zeros(T,int);a[n-1:]=x[:T-n+1]+1
            ids=np.unique(ids*(x.max()+2)+a,return_inverse=True)[1]
        order=np.argsort(ids,kind='stable')
        # For each forecast subtract all items in earlier groups from the prefix count.
        g=ids[order];starts=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]])
        start=starts[g];end=np.arange(T)
        for lag in range(1,delay):
            end[lag:]-=(g[lag:]==g[:-lag]) & (order[lag:]-order[:-lag]<delay)
        cs=np.vstack([np.zeros((1,k),int),labels[order].cumsum(0)])
        count=cs[end]-cs[start]
        count[order<n-1]=0
        p[order]=(8*p[order]+count)/(8+count.sum(1,keepdims=True))
        size+=len(np.unique(ids[max(0,n-1):T-delay+1]))
        if n in lengths:out[n]=p.copy(),size
    return out
def check(x,y,k,delay,L,p):
    for t in [0,1,3,4,6,11,100,8192,12287]:
        f=np.full(k,1/k)
        ix=np.arange(max(0,t-delay+1))
        for n in range(min(L,t+1)+1):
            if n:
                ix=ix[ix>=n-1];ix=ix[x[ix-n+1]==x[t-n+1]]
            f=(8*f+np.bincount(y[ix],minlength=k))/(8+len(ix))
        assert np.allclose(f,p[t],atol=1e-12)
def trial(x,k,verify):
    lower,cost=unit(x[:T],x[1:T+1],k,1,[8])[8]
    top=np.argsort(-lower,axis=1,kind='stable');msg=4*(k*top[:,0]+top[:,1])+np.minimum(3,(4*lower.max(1)).astype(int))
    y=x[4:];up=unit(msg,y,k,4,[1,8]);flat=unit(x[:T],y,k,4,[1,8,15])
    if verify:
        check(x[:T],x[1:T+1],k,1,8,lower)
        for a,u in [(msg,up),(x[:T],flat)]:
            for n,(p,_) in u.items():check(a,y,k,4,n,p)
    ix=np.arange(8192,8208);models={};sel=slice(8192,None)
    for name,u,n in [('repeat',up,8),('one',up,1),('long',flat,15),('short',flat,8),('now',flat,1)]:
        p,c=u[n];q=p[sel];v=y[sel]
        models[name]=dict(entries=c+(cost if u is up else 0),acc=(q.argmax(1)==v).mean(),
          loss=-np.log2(q[np.arange(len(v)),v]).mean(),brier=((q-np.eye(k)[v])**2).sum(1).mean(),
          outputs=p[ix].round(6).tolist())
    return dict(models=models,lower=lower[8178:8208].round(6).tolist(),x=x[8178:8212].tolist(),messages=msg[8178:8208].tolist(),cost=cost)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,**{w:trial(x,k,i==1740) for w,x,k in streams(i)}) for i in range(1740,1760)]))
