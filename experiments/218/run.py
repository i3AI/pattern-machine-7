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
def layer(z,K,multiple):
    p,num,_,_,freq=unit(z,K);ix=np.arange(len(z));last=np.r_[0,z[:-1]]
    if multiple:
        A,_=counts(last,z,K);ordinary=(A*2>=A.max(1,keepdims=True))
    else:ordinary=np.arange(K)==freq[:,None]
    ev=~ordinary[ix,z];ev[0]=True
    c,_=counts(last,ev.astype(int),2);haz=(c[:,1]+1)/(c.sum(1)+2);haz[ordinary.all(1)]=0
    def combine(q):
        U=q[np.cumsum(ev)-ev];A=U*~ordinary;B=p*ordinary
        pred=haz[:,None]*A/np.maximum(1e-20,A.sum(1,keepdims=True))+(1-haz[:,None])*B/B.sum(1,keepdims=True)
        return pred
    return num+K,ev,haz,combine
def forward(z,K,multiple):
    n,e,h,f=layer(z,K,multiple);m,g,_,G=layer(np.r_[z[e],0],K,multiple)
    top,k,*_=unit(np.r_[z[e][g[:-1]],0],K)
    upper=G(top);emitted=np.zeros(len(z),bool);emitted[e]=g[:-1]
    return f(upper),n+m+k,e,emitted,h,upper[np.cumsum(e)-e]
def run(seed):
    r=np.random.default_rng(seed);n=65536;ix=np.arange(n)
    depart=(ix%3==0)&(r.random(n)<.35);depart[0]=False
    local=np.cumsum(depart)%3
    event=depart&(local==0)&(r.random(n)<.3)
    direction=r.choice([-1,1])*np.cumprod(np.where(event&(r.random(n)<.1),-1,1))
    region=(r.integers(5)+np.cumsum(direction*event))%5
    perm=r.permutation(90);physical=9*region+3*local+ix%3;z=perm[2*physical+r.integers(2,size=n)]
    label=np.argsort(perm)//2;test=ix>=n//2;change=test&event;new=np.arange(45)[None,:]//9!=np.roll(region,1)[:,None]
    ids=np.where(change)[0][-10:];ids=np.ravel(np.stack([ids-1,ids],1))
    T=np.zeros((90,90));np.add.at(T,(z[:n//2-1],z[1:n//2]),1)
    m=identity((T/T.sum(1,keepdims=True))[:,None,:])
    out=dict(seed=seed,ids=ids,symbols=z[ids],hist=[z[t-24:t] for t in ids],mode=label//9,truth=event[ids],models={},correct=bool(np.array_equal(m[:,None]==m[None,:],label[:,None]==label[None,:])))
    for key,code in dict(short=np.arange(90),raw=np.arange(90),set=np.arange(90),grouped=m,given=label).items():
        K=code.max()+1;D=np.eye(K)[code].T*(np.bincount(z[:n//2],minlength=90)+.5);D/=D.sum(1,keepdims=True)
        if key=='short':
            P,rows,*_=unit(z,K);e=g=np.zeros(n,bool);h=np.zeros(n);U=np.zeros_like(P)
        else:P,rows,e,g,h,U=forward(code[z],K,key=='set')
        assert np.allclose(P.sum(1),1)
        loss=-np.log(P[ix,code[z]]*D[code[z],z]);physicalP=P[change]@(D@np.eye(45)[label])
        model=dict(n=K,loss=loss[test].mean(),atChange=loss[change].mean(),accuracy=((physicalP*new[change]).argmax(1)==physical[change]).mean(),updates=e.sum()+g.sum(),rows=rows,forecast=P[ids]@D,upper=U[ids]@D,hazard=h[ids],emit=e[ids],mapping=code)
        for tag,flag,target in [('mode',e,depart),('region',g,event)]:
            model[tag+'Precision']=(flag&target&test).sum()/max(1,(flag&test).sum())
            model[tag+'Recall']=(flag&target&test).sum()/(target&test).sum()
        out['models'][key]=model
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(12000,12020)],default=lambda x:x.tolist(),allow_nan=False))
