from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
def counts(keys,z,K):
    # Stable ordering plus prefix differences excludes the current outcome.
    ix=np.argsort(keys,kind='stable');v=keys[ix];m=len(ix)
    first=np.maximum.accumulate(np.where(np.r_[True,v[1:]!=v[:-1]],np.arange(m),0))
    total=np.zeros((m+1,K),np.int32)
    total[1+np.arange(m),z[ix]]=1
    np.cumsum(total,axis=0,out=total)
    out=np.empty((m,K),np.int32);out[ix]=total[:-1]-total[first]
    return out,len(np.unique(keys))
def unit(z,K,L=3):
    n=len(z);keys=np.zeros(n,dtype=np.int64);p=np.full((n,K),1/K);rows=0
    for h in range(L+1):
        if h:
            keys=np.unique(keys[1:]*K+z[:n-h],return_inverse=True)[1]
        A,k=counts(keys,z[h:],K);rows+=k
        p[h:]=(A+4*p[h:])/(A.sum(1,keepdims=True)+4)
        if h==1:mode=np.r_[0,A.argmax(1)]
        if h==min(L,3):short=p.copy();size=rows
    return p,rows,short,size,mode

import runpy
identity=runpy.run_path(str(here.parent/'190/run.py'))['identity']

def detect(z,K):
    ix=np.arange(len(z));last=np.r_[0,z[:-1]]
    A,_=counts(last,z,K);freq=A.argmax(1);ev=freq!=z;ev[0]=True
    c,_=counts(last,ev.astype(int),2);haz=(c[:,1]+1)/(c.sum(1)+2)
    def combine(U):
        A=U[np.cumsum(ev)-ev];A[ix,freq]=0;A*=(haz/A.sum(1))[:,None];A[ix,freq]=1-haz
        return A
    return ev,haz,combine
def group(z,K):
    T=np.zeros((K,K));np.add.at(T,(z[:-1],z[1:]),1)
    F=T/np.maximum(1,T.sum(1,keepdims=True))
    return identity(np.hstack([F,np.diag(T.sum(1)==0)])[:,None,:])
def decode(z,m):
    D=np.eye(m.max()+1)[m].T*(np.bincount(z,minlength=len(m))+.5)
    return D/D.sum(1,keepdims=True)
def run(seed):
    r=np.random.default_rng(seed);n=131072;ix=np.arange(n)
    depart=(ix%3==0)&(r.random(n)<.35);depart[0]=False
    local=np.cumsum(depart)%3
    event=depart&(local==0)&(r.random(n)<.3)
    direction=r.choice([-1,1])*np.cumprod(np.where(event&(r.random(n)<.1),-1,1))
    region=(r.integers(5)+np.cumsum(direction*event))%5
    t=98304;test=ix>=t;change=test&event;form=r.integers(2,size=depart.sum()+1)[np.cumsum(depart)]
    physical=18*region+6*local+3*form+ix%3;perm=r.permutation(180);z=perm[2*physical+r.integers(2,size=n)]
    label=np.argsort(perm)//2;new=np.arange(15)[None,:]//3!=np.roll(region,1)[:,None]
    def profile(v,k):
        T=np.zeros((k,k));np.add.at(T,(v[:-1],v[1:]),1)
        return T/np.maximum(1,T.sum(1,keepdims=True))
    m=group(z[:t],180);K=m.max()+1;X=m[z[:t]];v=X[detect(X,K)[0]];g=group(v,K)
    F=dict(symbolNext=profile(z[:t],180),firstNext=profile(X,K)[m],entryNext=profile(v,K)[m])
    rows=np.where(test&depart)[0];M=physical[rows]//6;V=form[rows]
    out=dict(seed=seed,groups=g.max()+1,width=K,models={},examples=[])
    keys=['raw','first','second',*F,'ridge'];stats={k:[] for k in keys}
    for j in range(128):
        y=r.integers(2,size=15);a=r.integers(2,size=15);support=perm[12*np.arange(15)+6*a+r.integers(2,size=15)]
        pick=rows[V!=a[M]];target=physical[pick]//6;query=z[pick];true=np.stack([y,r.integers(2,size=15),1-y])[:,target]
        x,c=np.unique(query,return_inverse=True);answers={}
        for k,code in dict(raw=np.arange(180),first=m,second=g[m]).items():
            match=code[x,None]==code[support];N=match.sum(1)
            answers[k]=np.where(N>0,match@y/np.maximum(1,N),.5)
        for k,F0 in F.items():
            dist=abs(F0[x,None]-F0[support]).sum(2)/2
            answers[k]=y[dist.argmin(1)]
        B=F['entryNext'][support];w=np.linalg.solve(B@B.T+.01*np.eye(15),y-.5)
        answers['ridge']=np.clip(.5+F['entryNext'][x]@B.T@w,0,1)
        if j<5:
            idx=np.array([np.where(target==l)[0][0] for l in range(15)])
            out['examples'].append(dict(support=support,labels=y,queries=query[idx],targets=true[:,idx],first=m[query[idx]],second=g[m[query[idx]]],labeledFirst=m[support],labeledSecond=g[m[support]],profiles=F['entryNext'][query[idx]],training=F['entryNext'][support],answers={k:q[c[idx]] for k,q in answers.items()}))
        for k,q in answers.items():
            val=q[c];stats[k].append(np.stack([((val>.5)==true).mean(1),((val-true)**2).mean(1)]))
    for k,values in stats.items():
        avg=np.mean(values,0)
        out['models'][k]={tag:dict(accuracy=avg[0,l],error=avg[1,l]) for l,tag in enumerate(['shared','independent','reversed'])}
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(12400,12420)],default=lambda x:x.tolist(),allow_nan=False))
