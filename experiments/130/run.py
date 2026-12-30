import numpy as np,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'128/run.py'))
group,pool,calc=[alg[k] for k in ('group','pool','calc')]
names=['three','four','bins']
def splits(D,J):
    return [group(np.concatenate(D[:3],1)),group(np.concatenate(D,1)),group(J)]
def run(seed):
    r=np.random.default_rng(seed);t=r.permutation([0,0,1,1]);t=t^t[0]
    alias=np.array([np.where(t==k)[0] for k in range(2)])
    flips=r.random(2048)<.15;ind=r.integers(2,size=2051);init=r.integers(2,size=3)
    triples=np.indices((4,4,4)).reshape(3,-1).T;weights=np.array([4,2,1]);real=t[triples]@weights
    bins=r.permutation(np.arange(64)%16);out=dict(seed=seed,classes=t,bins=bins)
    for name in ['visible','hidden','parity']:
        Y=calc(real,name=='visible') if name!='parity' else (real^(real>>1)^(real>>2))&1
        truth=(.15+.7*(Y[:,None]==t))/2
        keys=list(alias[init,ind[:3]]);raw=int(np.array(keys)@[16,4,1]);sent=np.zeros(3,int)
        D=np.zeros((4,4,4));J=np.zeros((4,16));U=np.zeros((3,8,4));F=np.zeros((64,4));G=np.zeros((8,4))
        errors=[];losses=[];ok=[]
        for i in range(2048):
            gs=np.array(splits(D,J));sent=(2*sent+gs[:,raw%4])%8
            p={k:pool(C,group(C))[z] for k,C,z in zip(names,U,sent)}
            p.update(flat=pool(F,group(F))[raw],given=pool(G,group(G))[real[raw]],oracle=truth[raw])
            v=alias[Y[raw]^flips[i],ind[i+3]]
            errors.append([((q-truth[raw])**2).sum() for q in p.values()]);losses.append([-np.log2(q[v]) for q in p.values()]);ok.append((gs==t).all(1))
            for j in range(min(4,len(keys))):D[j,keys[-1-j],v]+=1
            J[keys[-3],bins[(raw%16)*4+v]]+=1
            U[np.arange(3),sent,v]+=1;F[raw,v]+=1;G[real[raw],v]+=1
            raw=(4*raw+v)%64;keys.append(v)
        assert J.sum()==2048 and D[3].sum()==2047
        def floor(c):
            avg=np.array([truth[c==x].mean(0) for x in c])
            return ((avg-truth)**2).sum(1).mean()
        d=dict(keys=keys,models={})
        for k,g,C in zip(names+['flat','given'],splits(D,J)+[None,t],list(U)+[F,G]):
            code=g[triples]@weights if g is not None else np.arange(64)
            u=group(C);val=pool(C,u)[code]
            d['models'][k]=dict(code=g,inputs=code,groups=u[code],outputs=val,lowerFloor=floor(code),floor=floor(u[code]),probeError=((val-truth)**2).sum(1).mean())
        d['truth']=truth
        for label,sl in [('early',slice(256)),('late',slice(1024,None))]:
            d[label]=dict(error=dict(zip(p,np.mean(errors[sl],0))),loss=dict(zip(p,np.mean(losses[sl],0))),correct=dict(zip(names,np.mean(ok[sl],0))))
        out[name]=d
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(3200,3220)],default=lambda a:a.tolist()))
