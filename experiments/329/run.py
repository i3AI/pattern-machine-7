import numpy as np,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.context_v2 import update
from pm7.reader_v1 import Reader,align,products
def generate(seed):
    rng=np.random.default_rng(seed)
    n=16384
    def frame():return np.linalg.qr(rng.normal(size=(8,8)))[0]
    signs=rng.choice([-1,1],(2,n,2))
    latent=rng.normal(size=(2,n,8))
    rho=np.array([.85,-.75])
    for t in range(1,n):
        latent[:,t,:2]=rho*latent[:,t-1,:2]+np.sqrt(1-rho**2)*latent[:,t,:2]
    latent[:,:,2:4]=.12*signs
    latent[:,:,4:]*=np.linspace(.4,1.1,4)
    x=latent@np.stack([frame(),frame()])
    effects=signs.prod(0)
    a=rng.choice([-1,1],n)
    lag=rng.permutation([5,13])
    g=rng.choice([-1,1],size=(n,2)).astype(float)
    for j,h in enumerate(lag):g[h:,j]=a[:-h]*effects[:-h,j]
    g+=rng.normal(0,.1,g.shape)
    random=np.stack([frame()[:,:4],frame()[:,:4]])
    G=rng.normal(size=(n,2))
    return x,a,g,random,effects,lag,G/np.linalg.norm(G,axis=1,keepdims=True)

def process(x,a,g,random,check=False):
    n=len(a)
    live,aligned,fixed=[random.copy() for _ in range(3)]
    raw=products(x)
    history=np.zeros((3,2,n,4))
    readers=[Reader(16),Reader(16),Reader(64)]
    pred=np.zeros((n,5,16,2))
    stops=sorted(set([0,n]+list(range(272,n,256))+list(range(2048,n,1024))))
    for t,b in zip(stops,stops[1:]):
        if t>=272 and (t-16)%256==0:
            ix=np.arange(t-272,t-16)
            y=(a[ix,None,None]*g[ix[:,None]+np.arange(1,17)]).reshape(256,32)
            assert ix[-1]+16<t
            for j,r in enumerate(readers):
                r.observe(products(history[j][:,ix]) if j<2 else raw[ix],y)
        if t>=2048 and t%1024==0:
            j=(t//1024)%2
            sl=slice(t-2048,t)
            z=x[j,sl]
            live[j]=update(z,a[sl],g[sl],history[0,1-j,sl])
            aligned[j]=align(z,aligned[j],live[j])
            context=x[1-j,sl]@random[1-j]
            context/=np.sqrt((context**2).mean(0))
            fixed[j]=update(z,a[sl],g[sl],context)
        for k,Q in enumerate([live,aligned,fixed]):
            history[k,:,t:b]=x[:,t:b]@Q
        r=readers[2]
        for j,Q in enumerate([live,aligned,live,fixed,None]):
            if j<2:
                F=readers[j].fit()
                p=products(history[j,:,t:b])
            elif j<4:
                frame=np.kron(*Q)
                p=products(history[0 if j==2 else 2,:,t:b])
                F=r.fit(frame)
                if check and t in (3072,8192):
                    old=products(x[:,:r.count]@Q)
                    assert np.allclose(old.T@old,frame.T@r.C@frame)
                    assert np.allclose(raw[t:b]@frame,p)
                    ix=np.arange(r.count)
                    truth=(a[ix,None,None]*g[ix[:,None]+np.arange(1,17)]).reshape(-1,32)
                    assert np.allclose(old.T@truth,frame.T@r.B)
            else:
                frame=r.whiten()
                F=r.fit(frame)
                p=raw[t:b]@frame
            pred[t:b,j]=(p@F).reshape(-1,16,2)
    return pred,history
def run(seed):
    x,a,g,random,effects,lag,G=generate(seed)
    p,h=process(x,a,g,random,seed==32900)
    if seed==32900:
        X=x.copy();Y=g.copy();Y[4096:]*=-1;X[:,4096:]*=-1
        pp,hh=process(X,a,Y,random)
        assert np.array_equal(pp[:4096],p[:4096]) and np.array_equal(hh[:,:,:4096],h[:,:,:4096])
    estimates=p.sum(2)
    pick=np.where((estimates*G[:,None]).sum(2)>=0,1,-1)
    value=(effects*G).sum(1)
    loss=abs(value[:,None])-pick*value[:,None]
    windows=loss.reshape(4,4096,5).mean(1)
    delays=(p[-4096:]**2).mean(0).argmax(1)+1
    last=windows[-1]
    passed=(last<=min(.12,last[2]+.05))&(delays==lag).all(1)
    def example(i):
        return dict(t=i,x=x[:,i],goal=G[i],truth=effects[i],messages=h[:,:,i],pred=estimates[i],pick=pick[i],loss=loss[i])
    examples=[]
    for j in range(4):
        z=loss[j*4096:(j+1)*4096]
        examples.extend(example(j*4096+i) for i in [0,z[:,1].argmax(),(z[:,0]-z[:,1]).argmax()])
    return dict(seed=seed,lag=lag,delays=delays,windows=windows,passed=passed,adaptive=bool(last[2]+.05<=last[3]),joint=last+.05<=last[4],examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(32900,32920)],default=lambda x:x.tolist(),allow_nan=False))
