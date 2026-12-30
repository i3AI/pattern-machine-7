from pathlib import Path
import numpy as np,json,runpy,math
here=Path(__file__).resolve().parent
infer=runpy.run_path(str(here.parent/'154/run.py'))['infer']
def canon(g):
    return np.unique(g,return_index=True,return_inverse=True)[1][np.unique(g,return_inverse=True)[1]]
def add(m,g):
    g=canon(g)
    if not any(np.array_equal(g,v) for v in m):m.append(g)
def cluster(p):
    p=p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12);S=p@p.T
    g=np.arange(len(p));wt=np.ones(len(p));np.fill_diagonal(S,-np.inf)
    while len(S)>1 and S.max()>=.85:
        a,b=sorted(divmod(int(S.argmax()),len(S)))
        h=(wt[a]*S[a]+wt[b]*S[b])/(wt[a]+wt[b]);S[a]=h;S[:,a]=h;S[a,a]=-np.inf
        wt[a]+=wt[b];wt=np.delete(wt,b);S=np.delete(np.delete(S,b,axis=0),b,axis=1)
        g[g==b]=a;g[g>b]-=1
    return g
def learn(x,n):
    def counts(h):return np.bincount(x[:-h]*n+x[h:],minlength=n*n).reshape(n,n)
    m={k:[np.arange(n)] for k in ['repeat','direct','power']}
    c=counts(1);P=c/np.maximum(1,c.sum(1,keepdims=True));Q=P
    size=[]
    while len(c)>1:
        size.append(len(c));g=cluster(c)
        if len(np.unique(g))==len(c):break
        add(m['repeat'],g[np.unique(m['repeat'][-1],return_inverse=True)[1]])
        # align count indices to the canonical order of first occurrence
        g=np.unique(canon(g),return_inverse=True)[1]
        A=np.eye(g.max()+1,dtype=int)[g];c=A.T@c@A
    for h in range(1,math.ceil(math.log2(n))+1):
        add(m['direct'],cluster(counts(h)));add(m['power'],cluster(Q));Q=Q@P
    return m,size
def task(r,m,g):
    n=len(g);train,test=np.split(r.permutation(n),[n//2])
    a=r.integers(2,size=len(train));y=r.integers(2,size=n)[g];v=y[train]^(r.random(len(train))<.2)
    models={};cache={}
    for k,maps in {**m,'oracle':[g]}.items():
        for b in maps:
            if b.tobytes() not in cache:cache[b.tobytes()]=infer(b,train,v,test)
        pp,ll=map(np.array,zip(*(cache[b.tobytes()] for b in maps)))
        w=np.exp(ll-ll.max());w/=w.sum();p=w@pp
        acc=np.where(abs(p-.5)<1e-12,.5,(p>.5)==y[test]).mean()
        models[k]=dict(accuracy=acc,reward=.2+.6*acc,error=((p-y[test])**2).mean(),mass=sum(float(z) for z,b in zip(w,maps) if np.array_equal(b,g)),pred=p,weights=w)
    return dict(train=train,test=test,a=a,reward=(a==v).astype(int),target=y[test],models=models)
def world(r,b,L):
    n=b**L;perm=r.permutation(n);u=r.integers(n);x=[perm[u]]
    for digit in r.integers(b,size=4096):
        u=(u*b+digit)%n;x.append(perm[u])
    m,size=learn(np.array(x),n);m['given']=[canon(np.argsort(perm)%b**j) for j in range(L,-1,-1)]
    m['first']=m['repeat'][:2];sh=r.permutation(n);m['random']=[canon(g[sh]) for g in m['repeat']]
    def score(m,g):
        t=[task(r,m,g) for _ in range(32)]
        return dict(example=t[0],scores={k:{s:float(np.mean([z['models'][k][s] for z in t])) for s in ['accuracy','error','reward','mass']} for k in t[0]['models']})
    tasks=[score(m,g) for g in m['given'][1:-1]]
    null=r.integers(n,size=4097);mn,sn=learn(null,n)
    return dict(maps=m,size=size,stream=x,tasks=tasks,mean={k:np.mean([t['scores'][k]['accuracy'] for t in tasks]) for k in tasks[0]['scores']},null=dict(maps=mn,size=sn,stream=null,**score(mn,np.arange(n))))
if __name__=='__main__':
    rows=[]
    for seed in range(5700,5720):
        r=np.random.default_rng(seed);rows.append(dict(seed=seed,binary=world(r,2,6),ternary=world(r,3,4)))
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
