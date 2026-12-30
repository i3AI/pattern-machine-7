import numpy as np,json,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'073/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def source(rng,key):
    N=16384
    high=rng.choice(8,2,replace=False);prev=0;x=int(rng.integers(256))
    y=np.zeros(N,int);h=y.copy()
    for t,u in enumerate(rng.random(N)):
        h[t]=x;event=x%16==key
        b=y[t]=int(u<((.85 if prev in high else .25) if event else .5))
        if event:prev=(2*prev+b)%8
        x=(2*x+b)%256
    scores=np.zeros(64);rows=np.full((64,8),.5)
    for j in range(6):
        for k in range(2**j):
            c=2**j+k;idx=np.where(h%2**j==k)[0];v=np.r_[0,0,0,y[idx]]
            state=4*v[:-3]+2*v[1:-2]+v[2:-1]
            for z in range(8):
                ii=idx[state==z]
                p=m.frequency(ii,y[ii],m.W);late=ii>=N-m.W
                scores[c]+=np.log(2*np.where(y[ii],p,1-p))[late].sum()
                rows[c,z]=(.5+y[ii[late]].sum())/(1+late.sum())
    pick=int(scores.argmax())
    return pick,rows[max(1,pick)],scores
def world(seed):
    rng=np.random.default_rng(seed)
    key,other=rng.choice(16,size=2,replace=False)
    pick,forecast,scores=source(rng,key)
    B=32;Q=128;ix=np.arange(B)
    inputs=rng.integers(2,size=(512+17*Q,B));pol=rng.integers(2,size=B)
    mem=np.zeros((B,64),int);depth=2**np.arange(6);h=np.zeros(B,int)
    saved=[]
    for t,b in enumerate(inputs):
        if t>=512 and (t-512)%17==0:saved.append(mem.copy())
        idx=(depth+h[:,None]%depth)
        mem[ix[:,None],idx]=(2*mem[ix[:,None],idx]+b[:,None])%8
        h=(2*h+b)%32
    states=np.stack(saved,axis=1)
    maj=np.array([int(z.bit_count()>=2) for z in range(8)])[states]
    noise=rng.random((B,Q))<.1
    def task(target):
        y=maj[:,:,target]^pol[:,None]^noise
        def fit(q,prior,ids):
            f=np.stack([q,1-q],axis=-1)
            ll=np.log(np.where(y[:,:,None,None],f,1-f))
            logits=np.log(prior)[None,None,:,None]+np.concatenate([np.zeros_like(ll[:,:1]),ll[:,:-1].cumsum(1)],1)
            w=np.exp(logits-logits.max((2,3),keepdims=True));w/=w.sum((2,3),keepdims=True)
            z=(w*f).sum((2,3))
            wt=w[:,:,np.array(ids)==target,:].sum((2,3))
            return stat(z,wt)
        demo=[0,1,7,15,31,96,127]
        def stat(z,wt):
            err=(z-y)**2
            return dict(early=err[:,1:8].mean(),middle=err[:,8:32].mean(),late=err[:,96:].mean(),all=err.mean(),
                 weigthearly=wt[:,1:8].mean(),weightlate=wt[:,96:].mean(),samples=z[0,demo].round(6).tolist())
        f=.1+.8*maj
        uniform=np.ones(63)/63;prior=.5*uniform;prior[max(1,pick)-1]+=.5
        models=dict(scratch=fit(f[:,:,1:],uniform,np.arange(1,64)),transfer=fit(f[:,:,1:],prior,np.arange(1,64)),
            fair=stat(np.full(y.shape,.5),np.zeros(y.shape)))
        for name,c in [('given',target),('frozen',max(1,pick)),('raw',1)]:
            models[name]=fit(f[:,:,[c]],np.ones(1),[c])
        models['legacy']=fit(forecast[states[:,:,[max(1,pick)]]].clip(.1,.9),np.ones(1),[max(1,pick)])
        return dict(target=int(target),models=models,examples=[dict(n=j+1,input=inputs[512+17*j-128:512+17*j,0].tolist(),
             labels=y[0,:j].tolist(),actual=int(y[0,j]),history=int(states[0,j,target]),chosen=int(states[0,j,max(1,pick)]),
             truth=float(.1+.8*(maj[0,j,target]^pol[0]))) for j in demo])
    return dict(seed=seed,pick=pick,forecast=forecast.tolist(),scores=scores.tolist(),aligned=task(16+key),unrelated=task(16+other))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([world(i) for i in range(1440,1460)]))
