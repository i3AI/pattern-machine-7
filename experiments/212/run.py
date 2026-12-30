from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
def unit(s,u,y,cut=None):
    n=len(s);cut=n if cut is None else cut;prob=np.full((n,7,2),.5);E=np.full((n,7),-np.inf);E[:,0]=0
    actions=np.zeros(n,int);ix=np.arange(n)
    for h in range(1,7):
        actions+=np.roll(u,h-1)*(1<<(h-1))
        z=np.roll(s,h-1);key=(z<<h)+(actions&~1);valid=ix>=h-1
        for b in [0,1]:
            hits=valid&(u==b)&(ix<cut)
            order=np.argsort(key,kind='stable');k=key[order];new=np.r_[True,k[1:]!=k[:-1]]
            first=np.maximum.accumulate(np.where(new,ix,0))
            def prior(v):
                totals=np.r_[0,np.cumsum(v[order])[:-1]]
                return totals-totals[first]
            prob[order,h,b]=(prior(hits*y)+.5)/(prior(hits)+1)
        p=prob[ix,h,u];g=np.where(valid&(ix<cut),np.log(2*np.where(y,p,1-p)),0)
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
def run(seed,ordered):
    r=np.random.default_rng(seed);N=32768
    S,I,J,C=events(r,N,True);s,i,j,c=events(r,len(S));n=len(s);u=r.integers(2,size=n)
    v=c^np.bitwise_xor.reduceat(u,i);z=C^np.bitwise_xor.reduceat(v,I)
    y=r.integers(2,size=n);y[j]=v^(r.random(len(S))<.1)
    aux=r.integers(36,size=n);aux[j]=S;Y=r.integers(2,size=n);end=j[J];Y[end]=z^(r.random(N)<.1)
    long=J>I;reserved=np.where(long)[0][-8192:];keep=np.ones(N,bool);keep[reserved]=0
    order=np.r_[np.where(keep&~long)[0],np.where(keep&long)[0],reserved] if ordered else np.r_[np.where(keep)[0],reserved]
    begin=i[I][order];length=end[order]-begin+1;offset=np.cumsum(length)-length
    perm=np.repeat(begin-offset,length)+np.arange(n)
    assert np.array_equal(np.sort(perm),np.arange(n))
    truth=np.zeros(n,bool);truth[j]=1;bit=np.zeros(n,int);bit[j]=v
    s,aux,u,Y,truth,bit=[x[perm] for x in [s,aux,u,Y,truth,bit]]
    j=np.where(truth)[0];v=bit[j];end=offset+length-1
    pref=z[order]^u[end]^1;long=long[order];train=np.where(long[:24576])[0]
    low,ev,lag=unit(s,u,Y);emit=ev>5
    cut=offset[train[0]]
    frozen,e0,_=unit(s,u,Y,cut);fixed=e0>5;stored=(frozen>.5).astype(int)
    alt=s.copy();alt[cut:]=r.permutation(36)[s[cut:]]
    shuffle=(unit(alt,u,Y,cut)[0]>.5).astype(int)
    effective=np.zeros((n,2),int);effective[j]=v[:,None]^u[j,None]^np.arange(2)
    guess=(low>.5).astype(int);raw=np.tile(np.arange(2),(n,1));idx=np.arange(n)
    ids=np.r_[train[:2],train[-2:],24576,24577,26623,30720,32766,32767];ex=end[ids]
    out=dict(seed=seed,ticks=n,ends=len(j),emissions=emit.sum(),models={},events=ids,examples=[dict(s=s[offset[t]:end[t]+1],aux=aux[offset[t]:end[t]+1],u=u[offset[t]:end[t]+1],Y=Y[offset[t]:end[t]+1],truth=truth[offset[t]:end[t]+1],emit=emit[offset[t]:end[t]+1],lag=lag[offset[t]:end[t]+1],low=low[offset[t]:end[t]+1],frozen=frozen[offset[t]:end[t]+1],fixed=fixed[offset[t]:end[t]+1],preferred=pref[t]) for t in ids])
    for name,mapping,mask in [('live',guess,emit),('timing',guess,fixed),('meaning',stored,emit),('both',stored,fixed),('shuffle',shuffle,fixed),('given',effective,truth)]:
        action=mapping[idx,u];pred=np.full((n,2),.5)
        if mask.any():
            q,e,h=unit(aux[mask],action[mask],Y[mask])
            pred[mask]=np.take_along_axis(q,mapping[mask],axis=1)
        observed=pred[idx,u];loss=-np.log(np.where(Y,observed,1-observed));ok=pred[end].argmax(1)==pref
        M=dict(q=pred[ex],processed=mask.sum(),loss=loss[offset[24576]:].mean())
        for tag,sel in [('first',train[:2048]),('last',train[-2048:]),('early',np.arange(24576,26624)),('late',np.arange(30720,N))]:
            test=np.zeros(N,bool);test[sel]=1;at=np.repeat(test,length);t=at&truth
            M[tag]=.1+.8*ok[sel].mean()
            if tag=='late':M.update(recall=mask[t].mean(),correct=(action[t]==bit[t]).mean())
        out['models'][name]=M
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i,True) for i in range(11400,11420)],default=lambda x:x.tolist(),allow_nan=False))
