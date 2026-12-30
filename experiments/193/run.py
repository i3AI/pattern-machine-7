from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'192/run.py'));prev=a['prev'];choose=a['choose'];reduce=a['reduce']
def train(seed):
    r=np.random.default_rng(seed);ev=np.random.default_rng(seed+100000);true,phys,states,d=prev['dynamics']()
    S=r.choice([-1.,1.],(72,80));z=r.integers(72)
    def advance(count):
        nonlocal z
        u=r.integers(2,size=count);e=r.random(count)<.2;alias=r.integers(6,size=count)
        j=int(z//24);x=int(z//6%4);seq=np.empty(count,int)
        for i,step in enumerate((1-2*(u^e)).tolist()):
            if 0<=x+step<4:x+=step;j=(j+1)%3
            seq[i]=j*24+x*6+alias[i]
        z=seq[-1];return u,S[seq]+r.normal(0,.25,(count,80))
    _,X=advance(4096);C=np.empty((128,80));n=0
    for x in X/np.linalg.norm(X,axis=1)[:,None]:
        if n<128 and (not n or (C[:n]@x).max()<.6):C[n]=x;n+=1
    def encode(X):return (X@C[:n].T).argmax(-1)
    last=encode(X[-1:])[0];T=np.zeros((n,2,n),int);V=T.copy()
    for block in range(1,33):
        u,X=advance(4096);c=np.r_[last,encode(X)];last=c[-1]
        np.add.at(T if block%4 else V,(c[:-1],u,c[1:]),1)
    one,_,s1=choose(T,V);up,_,s2=choose(reduce(T,one),reduce(V,one))
    A=reduce(T+V,one);P=A/np.maximum(1,A.sum(-1,keepdims=True))
    X=np.repeat(S,64,axis=0)+ev.normal(0,.25,(72*64,80));test=one[encode(X)].reshape(72,64)
    freq=np.eye(len(A))[test].mean(1)
    return dict(seed=seed,states=states[::6],selection=[s1,s2],inputs=X[::384],codes=test[::6,0],upper=up,models={}),P,freq,true,ev,S,encode,one,up
def plan(P,freq,true,goal,reward):
    v=goal;actual=goal;val=reward
    for _ in range(6):
        opt=true@v;v=opt.max(1)
        q=P@val;val=q.max(1);pi=freq@q.argmax(1);r=true@actual
        actual=(1-pi)*r[:,0]+pi*r[:,1]
    return (v-actual).mean(0),q,opt
def fit(codes,labels,n):
    H=np.eye(n)[codes];count=H.sum(1);yes=(H*labels[:,:,None]).sum(1)
    bad=((yes>0)&(yes<count)).any(1)
    return np.where(count>0,yes/np.maximum(1,count),.5).T,np.where(bad,0.,2.**(-(count>0).sum(1)))
def run(seed):
    out,P,freq,true,r,S,encode,one,up=train(seed)
    family=r.permutation(np.repeat([0,1],64));g=r.integers(2,size=(12,128));g[:,family==1]=g[np.arange(12)%4][:,family==1]
    ix=np.stack([r.permutation(12) for _ in family]);support=ix[:,:8];held=ix[:,8:]
    labels=g.T[np.arange(128)[:,None],support];x=S[6*support+r.integers(6,size=support.shape)]+r.normal(0,.25,(*support.shape,80))
    codes=one[encode(x)];fine,ef=fit(codes,labels,len(P));coarse,ec=fit(up[codes],labels,up.max()+1);coarse=coarse[up]
    post=ec/np.maximum(1e-20,ec+ef);goal=np.repeat(g,6,axis=0)
    ids=np.concatenate([np.where(family==1)[0][:3],np.where((family==0)&(ec==0))[0][:3],np.where((family==0)&(ec>0))[0][:3]])
    out.update(goals=g[:,ids].T,family=family[ids],support=support[ids],labels=labels[ids],post=post[ids],ambiguous=int(((family==0)&(ec>0)).sum()),codesGiven=codes[ids])
    for k,w in dict(fine=0,coarse=1,hard=(post>.5)*1.,mixture=post,equal=.5,given=family).items():
        reward=fine*(1-w)+coarse*w;reg,q,opt=plan(P,freq,true,goal,reward)
        err=((freq[::6]@reward-g).T[np.arange(128)[:,None],held]**2).mean(1)
        out['models'][k]=dict(regret=reg.mean(),stock=reg[family==1].mean(),exact=reg[family==0].mean(),error=err.mean(),reward=reward[:,ids].T,q=q[:,:,ids].transpose(2,0,1))
    out['optimal']=opt[::6,:,ids].transpose(2,0,1)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(9500,9520)],default=lambda x:x.tolist(),allow_nan=False))
