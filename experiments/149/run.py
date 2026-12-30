import numpy as np,json,runpy,math
from pathlib import Path
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'146/run.py'))
merge=alg['merge']
def ward(C):
    n,roles,d=C.shape
    counts=C.sum(2,keepdims=True);x=np.where(counts>0,C/np.maximum(1,counts),1/d).reshape(n,-1)
    w=np.maximum(counts.sum((1,2)),1e-9);ids=np.arange(n);labels=np.arange(n);out={}
    def dist(i):
        return ((x[i]-x)**2).sum(1)/(1/w[i]+1/w)
    M=np.array([dist(i) for i in ids]);M[np.diag_indices(n)]=np.inf
    active=np.ones(n,bool)
    for k in range(n,0,-1):
        if k<=4:out[k]=np.searchsorted(ids[active],labels)
        if k==1:break
        a,b=divmod(int(M.argmin()),n)
        x[a]=(w[a]*x[a]+w[b]*x[b])/(w[a]+w[b]);w[a]+=w[b];active[b]=False;labels[labels==b]=a
        M[b,:]=np.inf;M[:,b]=np.inf
        d=dist(a);d[~active]=np.inf;d[a]=np.inf;M[a,:]=d;M[:,a]=d
    return out
def freq(C):return (C+.5)/(C.sum(-1,keepdims=True)+8)
half=np.array([math.lgamma(i+.5)-math.lgamma(.5) for i in range(16385)])/np.log(2)
whole=np.array([math.lgamma(i+8)-math.lgamma(8) for i in range(16385)])/np.log(2)
X=np.indices((16,16,16)).reshape(3,-1).T;wt=np.array([256,16,1])
def model(C):
    rows=C.reshape(16,16,16,16);P=ward(np.stack([rows.sum(axis=ax) for ax in [(1,2),(0,2),(0,1)]],1))
    choices={};scores={}
    for k,g in P.items():
        p=g[X]@[k*k,k,1];A=merge(C,p);U=ward(A[:,None,:]);U[0]=np.arange(k**3)
        for m,u in U.items():
            H=merge(A,u);scores[k,m]=16*np.log2(k)+(k**3*np.log2(m) if m else 0)+whole[H.sum(1).astype(int)].sum()-half[H.astype(int)].sum()
            choices[k,m]=(g,u,freq(H))
    def best(single):
        return choices[min((key for key in scores if (key[1]==0)==single),key=lambda key:(scores[key],key))]
    return choices,best(False),best(True)
def truth(t,k):
    g=t%k;u=np.indices((k,k,k)).reshape(3,-1)
    h=(u[0]+(u[1]%2)*(u[2]%2))%k
    labels=h[g[X]@[k*k,k,1]]
    return g,h,labels,.15/16+.85*(labels[:,None]==g)/(16/k)
def run(seed):
    r=np.random.default_rng(seed);t=r.permutation(np.arange(16)%4);x=r.integers(16,size=64)
    frames=[x];records=[];C=np.zeros((4096,16));A=C.copy();checks=[];qtest=r.choice(4096,16,replace=False)
    worlds={k:truth(t,k) for k in [2,4]}
    for i in range(256):
        k=4 if 80<=i<176 else 2;g,h,labels,P=worlds[k];q=np.stack([np.roll(x,1),x,np.roll(x,-1)],1)@wt
        if i%8==0:
            M,code,single=model(C);cum=model(A)[1] if i>32 else code
            tr=(g,h,freq(merge(C,labels)));d=dict(time=i,k=k,models={})
            unseen=C.sum(1)==0;direct=freq(C);direct[unseen]=freq(C.sum(0))
            for key,item in dict(code=code,cumulative=cum,binary=M[2,2],four=M[4,4],single=single,known=M[k,k],true=tr,direct=None).items():
                if item:
                    c,u,v=item;j=int(c.max()+1);rows=u[c[X]@[j*j,j,1]];prob=v[rows]
                    m=dict(k=j,m=len(v),code=c,labels=u,groups=rows[qtest])
                else:prob=direct;m={}
                assert np.allclose(prob.sum(1),1)
                tv=abs(prob-P).sum(1)/2
                d['models'][key]=dict(**m,tv=tv.mean(),unseen=tv[unseen].mean(),live=tv[q].mean(),outputs=prob[qtest])
            checks.append(d)
        y=np.array([np.flatnonzero(g==j) for j in range(k)])[labels[q],r.integers(16//k,size=64)]
        y=np.where(r.random(64)<.15,r.integers(16,size=64),y)
        if len(records)==32:
            a,b=records.pop(0);np.add.at(C,(a,b),-1)
        records.append((q,y));np.add.at(C,(q,y),1);np.add.at(A,(q,y),1);x=y;frames.append(x)
        assert C.sum()==64*min(i+1,32) and C.min()>=0
    late={};lag={}
    for n,i,j,k in [('first',0,10,2),('fine',10,22,4),('return',22,32,2)]:
        late[n]={l:np.mean([d['models'][l]['tv'] for d in checks[j-3:j]]) for l in checks[0]['models']}
        ok=[(p['k'],p['m'])==(k,k) and p['tv']<=.12 for p in [d['models']['code'] for d in checks[i:j]]]
        lag[n]=next((a*8 for a in range(len(ok)-1) if ok[a] and ok[a+1]),None)
    return dict(seed=seed,types=t,frames=frames,test=X[qtest],truth={str(k):w[3][qtest] for k,w in worlds.items()},checks=checks,late=late,lag=lag)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(5100,5120)],default=lambda a:a.tolist(),allow_nan=False))
