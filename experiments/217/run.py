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
    n=len(z);keys=np.zeros(n,dtype=np.int64);p=np.full((n,45),1/45);rows=0
    for h in range(L+1):
        if h:
            keys=np.unique(keys[1:]*45+z[:n-h],return_inverse=True)[1]
        A,k=counts(keys,z[h:],45);rows+=k
        p[h:]=(A+4*p[h:])/(A.sum(1,keepdims=True)+4)
        if h==1:mode=np.r_[0,A.argmax(1)]
        if h==min(L,3):short=p.copy();size=rows
    return p,rows,short,size,mode
def level(z):
    p,num,_,_,freq=unit(z);ix=np.arange(len(z));last=np.r_[0,z[:-1]]
    ev=freq!=z;ev[0]=True
    c,_=counts(last,ev.astype(int),2);haz=(c[:,1]+1)/(c.sum(1)+2)
    def combine(q):
        U=q[np.cumsum(ev)-ev];A=U.copy();A[ix,freq]=0;A*= (haz/A.sum(1))[:,None]
        A[ix,freq]=1-haz
        return A,U
    return p,num+45,ev,haz,combine
def forecasts(z):
    p,n,e,h,f=level(z);r,m,g,H,G=level(np.r_[z[e],0])
    s=np.r_[z[e],0][g[:-1].nonzero()[0]]
    # Predict the next rare symbol after each observed rare prefix.
    top,k,*_=unit(np.r_[s,0]);pair,l,*_=unit(np.r_[s,0],2)
    long,d,*_=unit(np.r_[z[e],0],24)
    emitted=np.zeros(len(z),bool);emitted[e]=g[:-1]
    return dict(short=(p,np.zeros_like(p),n-45),two=(*f(r),n+m-45),three=(*f(G(top)[0]),n+m+k),long=(*f(long),n+d),pair=(*f(G(pair)[0]),n+m+l)),e,emitted,h
def run(seed):
    r=np.random.default_rng(seed);n=65536;ix=np.arange(n)
    depart=(ix%3==0)&(r.random(n)<.35);depart[0]=False
    local=np.cumsum(depart)%3
    event=depart&(local==0)&(r.random(n)<.3)
    direction=r.choice([-1,1])*np.cumprod(np.where(event&(r.random(n)<.1),-1,1))
    region=(r.integers(5)+np.cumsum(direction*event))%5
    perm=r.permutation(45);z=perm[9*region+3*local+ix%3];label=np.argsort(perm)//9
    test=ix>=n//2;change=test&event;last=np.r_[0,z[:-1]];new=label[:,None].T!=label[last,None]
    ids=np.where(change)[0][-10:];ids=np.ravel(np.stack([ids-1,ids],1))
    data,e,g,h=forecasts(z)
    out=dict(seed=seed,ids=ids,symbols=z[ids],hist=[z[t-24:t] for t in ids],mode=label,truth=event[ids],models={},first=e.sum(),second=g.sum())
    for tag,flag,target in [('mode',e,depart),('region',g,event)]:
        out[tag+'Precision']=(flag&target&test).sum()/(flag&test).sum()
        out[tag+'Recall']=(flag&target&test).sum()/(target&test).sum()
    for key,(P,U,rows) in data.items():
        assert np.allclose(P.sum(1),1)
        loss=-np.log(P[ix,z])
        out['models'][key]=dict(loss=loss[test].mean(),atChange=loss[change].mean(),accuracy=((P*new).argmax(1)[change]==z[change]).mean(),updates=(0 if key=='short' else e.sum()+(g.sum() if key in ['three','pair'] else 0)),rows=rows,forecast=P[ids],upper=U[ids],hazard=h[ids],emit=e[ids])
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(11900,11920)],default=lambda x:x.tolist(),allow_nan=False))
