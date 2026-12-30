from pathlib import Path
import numpy as np,json,math
K=16
lg=np.array([[math.lgamma(n+a)-math.lgamma(a) for n in range(4097)] for a in [.5,1]])
def bank(x,v):
    t=np.maximum.accumulate(np.where(x[:,None]==np.arange(K),np.arange(len(x))[:,None],-1),0)
    return np.where(t<0 if v.ndim==1 else t[:,:,None]<0,0,v[t])
def fit(z,y,show):
    u=z[show];v=y[show]
    one=v@u;total=u.sum(0)
    n=np.stack([v.sum()-one,one],1);m=np.stack([len(v)-total,total],1)
    score=(lg[0,n]+lg[0,m-n]-lg[1,m]).sum(1)
    j=int(score.argmax())
    return j,(n[j]+.5)/(m[j]+1)
def run(seed,world):
    rng=np.random.default_rng(seed)
    a,b,c=map(int,rng.choice(K,3,replace=False));src=c if world=='conflict' else a
    def rand(n):return rng.integers(K,size=n),rng.integers(2,size=n)
    x,v=rand(2048);s,t=rng.random((2,2048))<.1
    h=bank(x,v);g=bank(x,h[:,src])[:,b] if world!='null' else rng.integers(2,size=len(x))
    i,p=fit(h,h[:,a],s&(np.arange(len(x))<1024))
    l=slice(1024,None);z=bank(x[l],h[l]).transpose(0,2,1).reshape(1024,-1)
    subset=rng.choice(K*K,K,replace=False)
    methods={}
    for name,u,ids in [('repeat',z[:,i*K:(i+1)*K],np.arange(i*K,i*K+K)),('full',z,np.arange(K*K)),('sample',z[:,subset],subset),('single',h[l],np.arange(K)),('current',v[l,None],[0])]:
        j,q=fit(u,g[l],t[l]);idx=int(ids[j])
        methods[name]=(list(divmod(idx,K)) if name in ('repeat','full','sample') else [idx] if name=='single' else [],q)
    def test(x,v,noise=None):
        h=bank(x,v);y=bank(x,h[:,src])[:,b] if noise is None else noise
        pred={}
        for name,(rule,q) in methods.items():
            state=v if not rule else h[:,rule[0]]
            if len(rule)==2: state=bank(x,state)[:,rule[1]]
            pred[name]=q[state]
        return y,p[h[:,i]],h[:,a],pred
    x,v=rand(4096);y,f,r,m=test(x,v,rng.integers(2,size=len(x)) if world=='null' else None)
    out=dict(A=a,B=b,C=c,first=i,firstAcc=((f>=.5)==r).mean(),models={},examples=[])
    for name,q in m.items():
        out['models'][name]=dict(rule=methods[name][0],ordinary=((q>=.5)==y).mean(),loss=-np.log2(np.where(y,q,1-q)).mean(),paired=0.,mass=0.,acc=0.)
    for n in range(128):
        x,v=rand(66);x=rng.choice(np.delete(np.arange(K),b),66);x[:2]=src,b;x[9::8]=src
        noise=rng.integers(2,size=66) if world=='null' else None
        ok={k:True for k in m}
        for j in range(2):
            y,f,r,m=test(x,v,noise)
            if n==0:out['examples'].append(dict(x=x.tolist(),v=v.tolist(),first=f.round(5).tolist(),target1=r.tolist(),target2=y.tolist(),pred={k:q.round(5).tolist() for k,q in m.items()}))
            for k,q in m.items():
                o=out['models'][k];hit=(q[-1]>=.5)==y[-1]
                ok[k]&=hit;o['mass']+=(q[-1] if y[-1] else 1-q[-1])/256;o['acc']+=float(hit)/256
            v[0]=1-v[0]
        for k in m:out['models'][k]['paired']+=float(ok[k])/128
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([dict(seed=i,**{w:run(i,w) for w in ['aligned','conflict','null']}) for i in range(1540,1560)]))
