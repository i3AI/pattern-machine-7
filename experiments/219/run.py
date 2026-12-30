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
    size=8192;maps=[np.arange(90)];T=np.zeros((90,90));prior=[np.full(90,.5)]
    for b in range(1,8):
        stop=b*size;begin=max(0,stop-size-1)
        np.add.at(T,(z[begin:stop-1],z[begin+1:stop]),1)
        F=T/np.maximum(1,T.sum(1,keepdims=True));unseen=T.sum(1)==0
        F=np.hstack([F,np.diag(unseen)])
        maps.append(identity(F[:,None,:]));prior.append(np.bincount(z[:stop],minlength=90)+.5)
    ids=np.array([np.where(event&(ix>=a)&(ix<a+size))[0][-1] for a in range(0,n,size)])
    ids=np.ravel(np.stack([ids-1,ids],1))
    out=dict(seed=seed,ids=ids,symbols=z[ids],hist=[z[t-24:t] for t in ids],mode=label//9,truth=event[ids],models={},counts=[m.max()+1 for m in maps])
    for key,seq in dict(reset=maps,replay=maps,early=maps[:1]+[maps[1]]*7,given=[label]*8).items():
        cuts=[0]+[b for b in range(1,8) if not np.array_equal(seq[b],seq[b-1])]+[8]
        loss=np.zeros(n);right=np.zeros(n);rows=updates=extra=0;blocks=[]
        aForecast=[];aUpper=[];aHaz=[];aEmit=[];aCode=[];flags=np.zeros(n,bool)
        for left,rightblock in zip(cuts,cuts[1:]):
            m=seq[left];K=m.max()+1;start=max(0,left*size-(4096 if key=='replay' else 0));stop=rightblock*size;extra+=left*size-start
            P,num,e,g,h,U=forward(m[z[start:stop]],K,False)
            rows=max(rows,num);updates+=e.sum()+g.sum()
            P[0]=1/K
            for b in range(left,rightblock):
                D=np.eye(K)[m].T*prior[b];D/=D.sum(1,keepdims=True)
                ind=ix[b*size:(b+1)*size];a=ind-start
                loss[ind]=-np.log(P[a,m[z[ind]]]*D[m[z[ind]],z[ind]])
                q=ind[event[ind]];phys=P[q-start]@(D@np.eye(45)[label])
                right[q]=(phys*new[q]).argmax(1)==physical[q]
                flags[ind]=g[a]
                sample=ids[2*b:2*b+2];aForecast.extend(P[sample-start]@D);aUpper.extend(U[sample-start]@D);aHaz.extend(h[sample-start]);aEmit.extend(e[sample-start]);aCode.extend(m[z[sample]])
                blocks.append(dict(n=K,loss=loss[ind].mean(),accuracy=right[q].mean(),reset=bool(b==left)))
        tail=ix>=49152
        out['models'][key]=dict(loss=loss.mean(),final=loss[tail].mean(),atChange=loss[tail&event].mean(),accuracy=right[tail&event].mean(),precision=(flags&event&tail).sum()/max(1,(flags&tail).sum()),recall=(flags&event&tail).sum()/(event&tail).sum(),rows=rows,updates=updates,extra=extra,blocks=blocks,resets=len(cuts)-2,forecast=aForecast,upper=aUpper,hazard=aHaz,emit=aEmit,codes=aCode)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(12100,12120)],default=lambda x:x.tolist(),allow_nan=False))
