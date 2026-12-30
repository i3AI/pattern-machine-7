import numpy as np,json
from pathlib import Path
def groups(seq,n):
    counts=np.zeros((n,n))
    np.add.at(counts,(seq[:-1],seq[1:]),1)
    rows=counts/np.maximum(np.linalg.norm(counts,axis=1,keepdims=True),1)
    sim=rows@rows.T
    code=np.arange(n)
    for a,b in zip(*np.where(np.triu(sim>=.5,1))):code[code==code[b]]=code[a]
    return np.unique(code,return_inverse=True)[1],sim
def collapse(x):return x[np.r_[True,x[1:]!=x[:-1]]]
def world(seed,null):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(48)
    place=perm//4;region=place//4
    p=np.arange(12)
    move=(p[:,None]!=p)/11 if null else .8/3*((p[:,None]//4==p//4)&(p[:,None]!=p))+.05*((p[:,None]//4+1)%3==p//4)
    T=.75*np.eye(12)+.25*move
    assert np.allclose(T.sum(1),1)
    N=32768
    R=rng.random(N+4096+8192+16)
    z=np.zeros(len(R),int);z[0]=rng.integers(12)
    cdf=T.cumsum(1)
    for i in range(1,len(z)):z[i]=np.searchsorted(cdf[z[i-1]],R[i])
    x=np.argsort(perm)[4*z+rng.integers(4,size=len(z))]
    assert np.array_equal(place[x],z)
    first,sim=groups(x[:N+1],48)
    seq=first[x[:N+1]]
    n=first.max()+1
    methods=dict(raw=np.arange(48),first=first,places=place,regions=region)
    for name,v in [('events',collapse(seq)),('ticks',seq),('stride',seq[::4]),('skip',first[collapse(x[:N+1])])]:
        c,S=groups(v,n)
        methods[name]=c[first]
    ix=np.arange(N+4096,N+4096+8192)
    truth=np.linalg.matrix_power(T,16)[z[ix]][:,place]/4
    assert np.allclose(truth.sum(1),1)
    y=x[ix+16]
    demo=np.r_[0,np.flatnonzero(np.diff(z[ix]))[:2]+1,np.flatnonzero(np.diff(z[ix]//4))[:2]+1]
    stats={}
    for name,c in methods.items():
        ref=place if name in ['first','places'] else region
        eq=c[:,None]==c
        diff=int(np.triu(eq!=(ref[:,None]==ref),1).sum())
        pred=np.diff(c[x[ix]])!=0
        boundaries=np.diff(ref[x[ix]])!=0
        tp=int((pred&boundaries).sum())
        scores=[]
        for budget in [512,4096]:
            table=np.full((c.max()+1,48),1/48)
            pre=0.
            for j in range(N,N+budget-16):
                if j>=N+16:table[c[x[j-16]],x[j]]+=1
                q=table[c[x[j]]];q=q/q.sum()
                pre+=(q@q+1-2*q[x[j+16]])/2
            for j in range(N+budget-16,N+budget):table[c[x[j-16]],x[j]]+=1
            assert np.isclose(table.sum(),budget-16+len(table))
            q=table[c[x[ix]]];q/=q.sum(1,keepdims=True)
            scores.append(dict(online=pre/(budget-16),distance=np.abs(q-truth).sum(1).mean()/2,
                log=-np.log(q[np.arange(len(y)),y]).mean(),examples=q[demo].round(6).tolist()))
        stats[name]=dict(map=c.tolist(),groups=int(c.max()+1),wrong=diff,events=int(pred.sum()),precision=tp/max(1,int(pred.sum())),
             recall=tp/int(boundaries.sum()),f1=2*tp/int(pred.sum()+boundaries.sum()),scores=scores)
    return dict(stats=stats,stream=x[ix[:96]].tolist(),examples=x[ix[demo]].tolist(),actual=y[demo].tolist(),
        truth=truth[demo].round(6).tolist(),emitted=len(collapse(seq)))
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([dict(seed=i,main=world(i,False),null=world(i,True)) for i in range(1100,1120)]))
