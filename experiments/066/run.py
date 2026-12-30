from pathlib import Path
import json,importlib.util,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'063/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def world(seed,level):
    rng=np.random.default_rng(seed)
    N=4096
    d=rng.permutation(48)//4
    fam=rng.permutation(12)//4
    busy=((rng.random((N,3))<.08).cumsum(0)+rng.integers(2,size=3))%2
    pulse=rng.random((N,12))<np.where(busy[:,fam],.60,.04)
    init=rng.integers(2,size=12)
    state=np.vstack([init,pulse])
    if not level:state=state.cumsum(0)%2
    sensors=state[:,d]^(rng.random((N+1,48))<.20)
    raw=np.arange(48)
    corr=m.m.group(sensors-sensors.mean(0),.25)
    lag=m.partition(sensors)
    def upper(c):
        avg=sensors@m.pool(c)
        v=np.where(avg==.5,sensors[:,np.unique(c,return_index=True)[1]],avg>.5).astype(int)
        pair=2*v[:-1]+v[1:]
        return [m.partition(np.array([0,b&1,(b>>1)&1,b>>2])[pair])[c] for b in range(1,8)]
    i,j=np.triu_indices(48,1)
    def relation(a,b):
        return np.where(a[i]==a[j],0,np.where(b[i]==b[j],1,2))
    def menu(c,groups):
        return np.stack([relation(c,g) for g in groups])
    direct=upper(raw)
    maps=dict(nested=menu(corr,upper(corr)),repeat=menu(lag,upper(lag)),parallel=menu(corr,direct),
        single=menu(raw,direct),agreement=menu(corr,[raw]),pooled=menu(raw,[raw]),given=menu(d,[fam[d]]))
    def evaluate(p):
        truth=relation(d[p],fam[d[p]])
        B=100
        ix=rng.random((B,len(i))).argsort(1)[:,:12]
        colors=rng.random((B,3)).argsort(1)
        labels=truth[ix]
        test=np.array([np.setdiff1d(np.arange(len(i)),u)[:4] for u in ix[:3]])
        den=np.bincount(truth)-np.eye(3)[labels].sum(1)
        models={}
        for name,M in maps.items():
            # One row per candidate, assignment, inferred relation, and true relation.
            counts=np.einsum('kbnr,bnt->kbrt',np.eye(3)[M[:,ix]],np.eye(3)[labels])
            total=np.array([np.bincount(c*3+truth,minlength=9).reshape(3,3) for c in M])
            left=total[:,None]-counts
            assert np.all(left>=0) and np.all(left.sum(2)==den)
            def prob(a):
                n=a.sum(-1,keepdims=True)
                return np.where(n,a/np.maximum(n,1),1/3)
            def cost(P):
                return ((P[...,None,:]-np.eye(3))**2).sum(-1)/2
            idx=np.arange(B)
            seen=counts[np.arange(len(M))[:,None,None],idx[None,:,None],M[:,ix]]-np.eye(3)[labels]
            loo=(((prob(seen)-np.eye(3)[labels])**2).sum(-1)/2).mean(2)
            loss=(left*cost(prob(counts))).sum(2)/den
            def save(k,sel):
                q=loss[sel,idx]
                examples=[]
                for h in range(3):
                    z=prob(counts[sel[h],h])[M[sel[h],test[h]]][:,np.argsort(colors[h])]
                    if h==0:
                        ix0=np.setdiff1d(np.arange(len(i)),ix[0])
                        zz=prob(counts[sel[0],0])[M[sel[0],ix0]]
                        assert np.isclose(((zz-np.eye(3)[truth[ix0]])**2).sum(1).mean()/2,(q[0]*den[0]).sum()/den[0].sum())
                    examples.append(z.round(6).tolist())
                models[k]=dict(balanced=q.mean(),average=(q*den).sum()/den.sum(),parts=q.mean(0).tolist(),
                    choice=(sel[:3]+1).tolist(),examples=examples)
            save(name,loo.argmin(0))
            if len(M)>1:
                save(name+'Best',loss.mean(2).argmin(0))
                if name in ['parallel','nested']:save(name+'Change',np.full(B,2))
        def pairs(t):
            return [np.stack([i[u],j[u],colors[h,truth[u]]],1).tolist() for h,u in enumerate(t[:3])]
        return dict(models=models,coverage=float((np.eye(3)[labels].sum(1)>0).all(1).mean()),train=pairs(ix),test=pairs(test))
    return dict(aligned=evaluate(raw),shuffled=evaluate(rng.permutation(48)))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,change=world(i,False),level=world(i,True)) for i in range(1280,1300)]))
