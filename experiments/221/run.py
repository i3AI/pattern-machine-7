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
def setdetect(z,K,cut):
    ix=np.arange(len(z));last=np.r_[0,z[:-1]]
    A,_=counts(last,z,K)
    if cut:
        T=np.zeros((K,K));np.add.at(T,(z[:cut-1],z[1:cut]),1)
        ordinary=(2*T>=T.max(1,keepdims=True))[last]
    else:ordinary=2*A>=A.max(1,keepdims=True)
    ev=~ordinary[ix,z];ev[0]=True
    c,_=counts(last,ev.astype(int),2);haz=(c[:,1]+1)/(c.sum(1)+2);haz[ordinary.all(1)]=0
    def combine(q):
        U=q[np.cumsum(ev)-ev]*~ordinary
        B=A*ordinary;empty=B.sum(1)==0;B[empty]=ordinary[empty]
        return haz[:,None]*U/np.maximum(1e-20,U.sum(1,keepdims=True))+(1-haz[:,None])*B/B.sum(1,keepdims=True)
    return ev,haz,combine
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
    ids=np.where(change)[0][-6:];ids=np.ravel(np.stack([ids-1,ids],1))
    out=dict(seed=seed,ids=ids,symbols=z[ids],hist=[z[i-24:i] for i in ids],mode=label//18,truth=event[ids],models={})
    for key,m in [('learned',group(z[:t],180))]:
        K=m.max()+1;D=decode(z[:t],m);X=m[z];e,h,f=detect(X,K);v=X[e];b=e[:t].sum()
        g=group(v[:b],K);lower=np.eye(90)[label];purity=(np.eye(K)[m].T@lower).max(1).sum()/180
        for name,M in [('repeat',g),('once',np.arange(K)),('set',np.arange(K)),('frozenSet',np.arange(K))]:
            J=M.max()+1;U=decode(v[:b],M);a=M[v];q=np.r_[a,0];second=np.zeros(n,bool)
            if name=='one':
                P,rows,*_=unit(X,K);upper=np.zeros((len(ids),K));ev=np.zeros(n,bool)
            else:
                ev=e
                if name=='long':
                    Q,rows,*_=unit(q,J,24)
                else:
                    sub,_,combine=setdetect(q,J,b if name=='frozenSet' else 0) if name in ['set','frozenSet'] else detect(q,J);second[e]=sub[:-1]
                    top,rows,*_=unit(np.r_[a[sub[:-1]],0],J,2);Q=combine(top);rows+=J
                B=Q@U;upper=B[(np.cumsum(e)-e)[ids]];P=f(B);rows+=K
            loss=np.zeros(n);loss[test]=-np.log(P[ix[test],X[test]]*D[X[test],z[test]]);probs=P[change]@(D@np.eye(15)[label//6])
            def measure(mark,truth):
                hit=(mark&truth&test).sum()
                return [hit/max(1,(mark&test).sum()),hit/(truth&test).sum()]
            typical=np.arange(90)%3==0
            mapped=np.array([M[m[perm[2*j]]] for j in np.where(typical)[0]])
            counts=np.eye(J)[mapped].T@np.eye(15)[np.arange(30)//2]
            out['models'][name]=dict(n=K,groups=np.unique(mapped).size,purity=purity,purity2=counts.max(1).sum()/30,loss=loss[test].mean(),atChange=loss[change].mean(),accuracy=((probs*new[change]).argmax(1)==physical[change]//6).mean(),rows=rows,updates=ev.sum()+second.sum(),forecast=P[ids]@D,upper=upper@D,hazard=h[ids],emit=ev[ids],codes=X[ids],modeStats=measure(ev,depart),regionStats=measure(second,event))
            del P
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(12300,12320)],default=lambda x:x.tolist(),allow_nan=False))
