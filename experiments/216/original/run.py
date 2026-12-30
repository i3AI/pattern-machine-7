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
def unit(z,L=3):
    n=len(z);keys=np.zeros(n,dtype=np.int64);p=np.full((n,18),1/18);rows=0
    for h in range(L+1):
        if h:
            keys=np.unique(keys[:-1]*18+z[:n-h],return_inverse=True)[1]
        A,k=counts(keys,z[h:],18);rows+=k
        p[h:]=(A+4*p[h:])/(A.sum(1,keepdims=True)+4)
        if h==1:mode=np.r_[0,A.argmax(1)]
        if h==3:short=p.copy();size=rows
    return p,rows,short,size,mode
def run(seed):
    r=np.random.default_rng(seed);n=65536;ix=np.arange(n)
    phase=ix%3;flag=(phase==0)&(r.random(n)<.22);flag[0]=False
    direction=r.choice([-1,1])*np.cumprod(np.where(flag&(r.random(n)<.1),-1,1))
    mode=(r.integers(6)+np.cumsum(direction*flag))%6
    perm=r.permutation(18);z=perm[3*mode+phase];label=np.argsort(perm)//3
    last=np.r_[0,z[:-1]];long,rows,short,size,freq=unit(z,24)
    new=label[None,:]!=label[last,None];truth=new[ix,z];truth[0]=False;test=ix>=n//2;change=test&truth
    ids=np.where(change)[0][-10:];ids=np.ravel(np.stack([ids-1,ids],1))
    out=dict(seed=seed,ids=ids,symbols=z[ids],hist=[z[t-24:t] for t in ids],mode=label,truth=truth[ids],models={})
    for k in ['short','long','change','frequent','surprise','given']:
        num=size;ev=np.zeros(n,bool);upper=np.zeros((len(ids),18));haz=np.zeros(n)
        if k=='long':pred=long;num=rows
        elif k=='short':pred=short
        else:
            mask={'change':np.arange(18)!=last[:,None],'frequent':np.arange(18)!=freq[:,None],'surprise':short<.3,'given':new}[k]
            ev=mask[ix,z];ev[0]=True
            q,extra,*_=unit(np.r_[z[ev],0]);num+=extra+18
            U=q[np.cumsum(ev)-ev];upper=U[ids]
            c,_=counts(last,ev.astype(int),2)
            haz=(c[:,1]+1)/(c.sum(1)+2);haz[mask.all(1)]=1;haz[~mask.any(1)]=0
            A=U*mask;B=short*~mask
            pred=haz[:,None]*A/np.maximum(1e-20,A.sum(1,keepdims=True))+(1-haz[:,None])*B/np.maximum(1e-20,B.sum(1,keepdims=True))
        loss=-np.log(pred[ix,z]);hit=(ev&change).sum()
        out['models'][k]=dict(loss=loss[test].mean(),atChange=loss[change].mean(),accuracy=((pred*new).argmax(1)[change]==z[change]).mean(),precision=hit/max(1,(ev&test).sum()),recall=hit/change.sum(),updates=ev.sum(),rows=num,forecast=pred[ids],upper=upper,hazard=haz[ids],emit=ev[ids])
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(11800,11820)],default=lambda x:x.tolist(),allow_nan=False))
