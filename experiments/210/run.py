from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
def unit(s,u,y):
    n=len(s);prob=np.full((n,7,2),.5);E=np.full((n,7),-np.inf);E[:,0]=0
    actions=np.zeros(n,int);ix=np.arange(n)
    for h in range(1,7):
        actions+=np.roll(u,h-1)*(1<<(h-1))
        z=np.roll(s,h-1);key=(z<<h)+(actions&~1);valid=ix>=h-1
        for b in [0,1]:
            hits=valid&(u==b)
            order=np.argsort(key,kind='stable');k=key[order];new=np.r_[True,k[1:]!=k[:-1]]
            first=np.maximum.accumulate(np.where(new,ix,0))
            def prior(v):
                totals=np.r_[0,np.cumsum(v[order])[:-1]]
                return totals-totals[first]
            prob[order,h,b]=(prior(hits*y)+.5)/(prior(hits)+1)
        p=prob[ix,h,u];g=np.where(valid,np.log(2*np.where(y,p,1-p)),0)
        order=np.argsort(z,kind='stable');k=z[order];new=np.r_[True,k[1:]!=k[:-1]]
        # Each symbol accumulates from zero. Never subtract the cumulative
        # sum of other symbols, which can change rounded ties on prefixes.
        for group in np.split(order,np.flatnonzero(new)[1:]):
            E[group,h]=np.r_[0,np.cumsum(g[group][:-1])]
        E[~valid,h]=-np.inf
    w=np.exp(E-E.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
    return np.einsum('ij,ijk->ik',w,prob),E.max(1),E.argmax(1)
def events(r,N,expose=False):
    L=r.integers(1,5,N);c=r.integers(2,size=N);end=L.cumsum()-1;start=end-L+1
    if expose:c[L==1]=0
    s=np.full(end[-1]+1,8);s[start]=2*(L-1)+c
    return r.permutation(36)[s*4+r.integers(4,size=len(s))],start,end,c
def run(seed,expose):
    r=np.random.default_rng(seed);N=32768
    S,I,J,C=events(r,N,expose);s,i,j,c=events(r,len(S));n=len(s);u=r.integers(2,size=n)
    v=c^np.bitwise_xor.reduceat(u,i);z=C^np.bitwise_xor.reduceat(v,I)
    y=r.integers(2,size=n);y[j]=v^(r.random(len(S))<.1)
    aux=r.integers(36,size=n);aux[j]=S;Y=r.integers(2,size=n);end=j[J];Y[end]=z^(r.random(N)<.1)
    low,ev,lag=unit(s,u,Y);emit=ev>5;true=np.zeros(n,bool);true[j]=1
    sep,se,_=unit(s,u,y)
    effective=np.zeros((n,2),int);effective[j]=v[:,None]^u[j,None]^np.arange(2)
    guess=(low>.5).astype(int);raw=np.tile(np.arange(2),(n,1));idx=np.arange(n)
    pref=z^u[end]^1;long=J>I
    ids=np.r_[np.arange(3),np.where(long)[0][-5:],np.where(~long)[0][-2:]];ex=end[ids]
    out=dict(seed=seed,ticks=n,ends=len(j),emissions=emit.sum(),models={},events=ids,examples=[dict(s=s[i[I[t]]:end[t]+1],aux=aux[i[I[t]]:end[t]+1],u=u[i[I[t]]:end[t]+1],Y=Y[i[I[t]]:end[t]+1],truth=true[i[I[t]]:end[t]+1],emit=emit[i[I[t]]:end[t]+1],lag=lag[i[I[t]]:end[t]+1],low=low[i[I[t]]:end[t]+1],sep=sep[i[I[t]]:end[t]+1],preferred=pref[t]) for t in ids])
    for name,mapping,mask in [('shared',guess,emit),('flat',raw,np.ones(n,bool)),('separate',(sep>.5).astype(int),se>5),('given',effective,true),('clock',guess,true)]:
        action=mapping[idx,u];pred=np.full((n,2),.5)
        if mask.any():
            q,e,h=unit(aux[mask],action[mask],Y[mask])
            pred[mask]=np.take_along_axis(q,mapping[mask],axis=1)
        observed=pred[idx,u];loss=-np.log(np.where(Y,observed,1-observed));ok=pred[end].argmax(1)==pref
        M=dict(q=pred[ex],processed=mask.sum(),loss=loss.mean())
        for tag,a,b in [('early',0,8192),('late',24576,N)]:
            t=slice(i[I[a]],end[b-1]+1);hit=(true[t]&emit[t]).sum()
            M[tag]=dict(success=.1+.8*ok[a:b].mean(),long=.1+.8*ok[a:b][long[a:b]].mean(),loss=loss[t].mean())
            if name=='shared':out[tag]=dict(precision=hit/max(1,emit[t].sum()),recall=hit/true[t].sum(),correct=(action[j][I[a]:J[b-1]+1]==v[I[a]:J[b-1]+1]).mean(),emitted=int(emit[t].sum()))
        out['models'][name]=M
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,symmetric=run(i,False),exposed=run(i,True)) for i in range(11200,11220)],default=lambda x:x.tolist(),allow_nan=False))
