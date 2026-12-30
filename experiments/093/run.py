from pathlib import Path
import numpy as np,json,math,itertools
N=1366*24
def stream(rng,perm,n,long=False):
    size=rng.integers(32,65,n) if long else np.full(n,24)
    g=np.cumsum(size)-size;b=g+(rng.integers(12,29,n) if long else rng.choice([4,6,8,10],n))
    v=rng.integers(2,size=size.sum());x=v.copy();x[g]+=2;x[b]+=4
    r=x.copy();r[g]^=1
    return perm[x],perm[r],g,b,v[g],rng.integers(2,size=n),rng.random((3,len(x)))
def gate(x,idx,rate,coin,config=None,frequency=False):
    a=x[idx];n=min(4096,len(idx)//2)
    if config is None:
        c=np.full((6,6),.5);np.add.at(c,(a[:n-1],a[1:n]),1)
        if frequency:c[:]=np.bincount(a[1:n],minlength=6)+.5
        p=c/c.sum(1,keepdims=True);tr=p[a[:n-1],a[1:n]]
        v=np.sort(tr)[int(rate*len(tr))];f=(len(tr)*rate-(tr<v).sum())/(tr==v).sum()
        config=p,v,f
    p,v,f=config;score=p[a[:-1],a[1:]]
    return idx[1:][(score<v)|((score==v)&(coin[idx[1:]]<f))],config
def filters(x,g,coins,conf=None):
    t=np.arange(len(x));C=conf or [None]*5
    a,A=gate(x,t,.25,coins[0],C[0]);b,B=gate(x,a,.25,coins[1],C[1])
    c,D=gate(x,t,1/16,coins[0],C[2]);d,E=gate(x,t,len(b)/len(x),coins[0],C[3])
    e,F=gate(x,t,1/16,coins[0],C[4],True)
    return dict(repeat=b,once=c,matched=d,rare=e,given=g),[A,B,D,E,F]
def states(x,ix):
    u=np.full(len(x),-1);u[ix]=ix
    prev=np.r_[-1,np.maximum.accumulate(u)[:-1]]
    return 7*x+np.where(prev<0,6,x[prev]),prev
def fit(x,ix,y):
    z,_=states(x,ix);n=np.bincount(3*z+y,minlength=126).reshape(42,3)
    p=n+1/3;return p/p.sum(1,keepdims=True),n
lg=np.array([[math.lgamma(i+j)-math.lgamma(j) for i in range(N+1)] for j in [1/3,1]])
def run(seed):
    rng=np.random.default_rng(seed);perm=rng.permutation(6)
    x,_,g,b,v,r,coins=stream(rng,perm,1366)
    rules,conf=filters(x,g,coins)
    normal=stream(rng,perm,512);long=stream(rng,perm,512,True)
    out=dict(seed=seed)
    for w,scene in [('normal',normal),('long',long),('control',normal)]:
        y=np.zeros(N,int);y[b]=1+(r if w=='control' else v)
        assert set(np.unique(y))=={0,1,2}
        best=-np.inf
        for pair in itertools.combinations(range(6),2):
            ix=np.where(np.isin(x,pair))[0];p,n=fit(x,ix,y)
            score=lg[0,n].sum()-lg[1,n.sum(1)].sum()
            if score>best:best=score;chosen=pair;winner=p
        tables={k:fit(x,ix,y)[0] for k,ix in rules.items()};tables['direct']=winner
        x0,x1,G,B,V,R,U=scene
        pred={k:[] for k in tables};examples=[]
        for j,X in enumerate([x0,x1]):
            Y=1+(R if w=='control' else V^j)
            test,_=filters(X,G,U,conf);test['direct']=np.flatnonzero(np.isin(X,chosen))
            examples.append([dict(input=X[l:h+1].tolist(),answer=int(Y[i]),start=int(l)) for i,(l,h) in enumerate(zip(G[:4],B[:4]))])
            for k,ix in test.items():
                z,last=states(X,ix);q=tables[k][z[B]];ok=q.argmax(1)==Y
                pred[k].append(dict(ok=ok,direction=(q[:,1:].argmax(1)+1==Y),loss=-np.log2(q[np.arange(len(B)),Y]),rate=len(ix)/len(X),
                    exact=last[B]==G,stale=(last[B]<G)&(last[B]>=0),examples=[dict(memory=int(z[h]%7),lag=int(h-last[h]) if last[h]>=0 else -1,pred=q[i].round(6).tolist(),writes=(ix[(ix>=l)&(ix<=h)]-l).tolist()) for i,(l,h) in enumerate(zip(G[:4],B[:4]))]))
        models={}
        for k,(a,d) in pred.items():
            o={f:np.mean([a[f],d[f]]) for f in ['ok','direction','loss','rate','exact']}
            o.update(paired=(a['ok']&d['ok']).mean(),stale=sum((e['ok']&e['stale']).sum() for e in [a,d])/max(1,a['ok'].sum()+d['ok'].sum()),examples=[a['examples'],d['examples']])
            models[k]=o
        out[w]=dict(models=models,examples=examples,chosen=chosen)
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1820,1840)]))
