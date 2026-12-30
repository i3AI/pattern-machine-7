from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
lib=runpy.run_path(str(here.parent/'257/run.py'))
def field(seed,p,N):
    r=np.random.default_rng(seed);x=r.integers(2,size=(32,32),dtype=np.int8);seq=[]
    for i in range(129+N):
        if i>=128:seq.append(x)
        u=r.random(x.shape)
        x=np.select([u<p,u<.76,u<.86,u<.96],[np.roll(x,1,1),x,np.roll(x,1,0),np.roll(x,-1,0)],r.integers(2,size=x.shape,dtype=np.int8))
    return np.array(seq)
def mean8(x,p):
    for _ in range(8):x=p*np.roll(x,1,2)+(.76-p)*x+.1*(np.roll(x,1,1)+np.roll(x,-1,1))+.02
    return x
def blocks(x,h):
    t,n,_=x.shape
    return x.reshape(t,n//h,h,n//h,h).transpose(0,1,3,2,4).reshape(t,n//h,n//h,h*h)
def ridge(x,y):
    X=x.reshape(-1,x.shape[-1]).astype(float);Y=y.reshape(len(X),-1)
    a=X.mean(0);b=Y.mean(0);X-=a
    W=np.linalg.solve(X.T@X+10*np.eye(len(a)),X.T@(Y-b))
    return W,b-a@W
def apply(x,m):return x@m[0]+m[1]
def ids(x,h,k):return blocks(x,h)@(k**np.arange(h*h))
def fit(x,h,k):
    step=h;z=blocks(x[::step],h);E=np.eye(k)
    y=E[z[1:]].mean(3)
    Y=np.concatenate([np.roll(y,s,ax) for ax in [1,2] for s in [1,-1]],-1)
    X=E[z[:-1]].reshape(*z[:-1].shape[:3],-1)
    reg=ridge(X,Y);idx=ids(x[:-1:step],h,k)
    size=k**(h*h);w=np.bincount(idx.ravel(),minlength=size);keys=np.arange(size)
    values=E[(keys[:,None]//(k**np.arange(h*h)))%k].reshape(size,-1)
    f=apply(values,reg);C,_=lib['fit'](f[w>0],4,w[w>0])
    return lib['assign'](f,C)
def around(X):
    return np.concatenate([np.roll(X,(i,j),(1,2)) for i in [-1,0,1] for j in [-1,0,1]],-1)
def run(seed):
    x=field(seed,.60,1536);train=x[:1025];test=[x[1024:],field(seed+50000,.44,512)]
    g=fit(train,2,2);u=fit(g[ids(train[::2],2,2)],2,4);d=fit(train,4,2)
    r=np.random.default_rng(seed+80000);g0=r.permutation(16)%4;u0=fit(g0[ids(train[::2],2,2)],2,4)
    def codes(x):
        raw=blocks(x,4);small=g[ids(x,2,2)]
        rep=u[ids(small,2,4)]
        return dict(repeat=rep,direct=d[ids(x,4,2)],count=np.digitize(raw.sum(-1),[6,8,10]),sample=2*raw[...,0]+raw[...,-1],random=u0[ids(g0[ids(x,2,2)],2,4)],first=blocks(small,2),detail=raw)
    def features(k,z):
        if k=='detail':return z.astype(float)
        return np.eye(4)[z].reshape(*z.shape[:3],-1)
    def pack(f):
        C=codes(f[::4]);Z={k:around(features(k,v[:-1:2])) for k,v in C.items()}
        y=blocks(f[8::8],4).mean(-1)
        A=around(np.eye(4)[C['repeat'][:-1]])
        B=np.concatenate([A,around(C['detail'][:-1])],-1)
        return C,Z,y,A,B,np.eye(4)[C['repeat'][1:]]
    C,Z,y,A,B,T=pack(train);models={k:ridge(v,y) for k,v in Z.items()}
    cl=[ridge(A,T),ridge(B,T)]
    out=dict(seed=seed,lower=g,upper=u)
    for key,f,p in zip(['same','shift'],test,[.6,.44]):
        C,Z,y,A,B,T=pack(f);target=blocks(mean8(f[:-1:8],p),4).mean(-1)
        assert target.shape==y.shape
        demo=(slice(0,4),3,3);rec={}
        for k,X in Z.items():
            q=apply(X,models[k])[...,0].clip(0,1)
            rec[k]=dict(error=((q-target)**2).mean(),observed=((q-y)**2).mean(),width=X.shape[-1],pred=q[demo],code=C[k][::2][demo])
        cv=[]
        for v,m in zip([A,B],cl):
            q=apply(v,m);cv.append(dict(error=((q-T)**2).sum(-1).mean(),pred=q[::2][demo]))
        def ratio(k):return rec['repeat']['error']/rec[k]['error']
        out[key]=dict(models=rec,closure=cv,inputs=f[:32:8,8:20,8:20],later=f[8:40:8,12:16,12:16],target=target[demo],actual=y[demo],next=C['repeat'][1::2][demo],ok=bool(ratio('direct')<=1.1 and max(ratio(k) for k in ['count','sample','random'])<=.9),adv=bool(ratio('direct')<=.9))
    out['passed']=all(out[k]['ok'] for k in ['same','shift'])
    out['advantage']=out['passed'] and all(out[k]['adv'] for k in ['same','shift'])
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(17300,17320)],default=lambda x:x.tolist(),allow_nan=False))
