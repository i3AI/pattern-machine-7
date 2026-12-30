from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
old=runpy.run_path(str(here.parent/'274/run.py'));C=old['combine'];bits=old['bits'];effect=old['effect']
def paths(rng,s,L,n):
    # 9 has both straight connections and no crossing.
    remain=[(np.arange(16)>0).astype(float)]
    for _ in range(L):remain.append(remain[-1][C].mean(1))
    state=np.full(n,9);x=[]
    for j in reversed(range(L)):
        nxt=C[state[:,None],s];weights=remain[j][nxt];cdf=weights.cumsum(1)
        idx=(rng.random((n,1))*cdf[:,-1:]>=cdf).sum(1)
        state=nxt[np.arange(n),idx];x.append(idx)
    assert np.all(state>0)
    return np.array(x).T,remain[-1][9]
def run(seed):
    rng=np.random.default_rng(seed);s=rng.permutation(16)
    ctx=np.array(np.unravel_index(rng.choice(1024,128,replace=False),(16,16,2,2))).T
    l,r,a,b=ctx.T
    def profile(f):return bits[C[C[s[l],f[...,None]],s[r]],a,b]
    base=profile(s);f=C[s[:,None],s];pair=profile(f)
    truth=np.argsort(s)[f];out=dict(seed=seed,s=s,ctx=ctx,models={},tests=[])
    for mode in ['active','random','fixed']:
        tab=np.zeros((16,16),int);probes=0;cases=[]
        for i,j in np.ndindex(16,16):
            ids=np.arange(16);trace=[]
            if mode=='fixed':
                ids=ids[np.all(base==pair[i,j],1)];probes+=128
            else:
                order=rng.permutation(128) if mode=='random' else np.arange(128)
                while len(ids)>1:
                    v=base[ids].sum(0);gain=np.minimum(v,len(ids)-v)
                    if not gain.max():break
                    k=gain.argmax() if mode=='active' else order[np.flatnonzero(gain[order])[0]]
                    probes+=1;response=pair[i,j,k];ids=ids[base[ids,k]==response]
                    trace.append([k,response,len(ids)])
            tab[i,j]=ids[0]
            if i==0:cases.append(trace)
        I,J,K=np.indices((16,16,16))
        out['models'][mode]=dict(probes=probes,total=3072+probes,exact=bool(np.array_equal(tab,truth)),assoc=bool(np.array_equal(tab[tab[I,J],K],tab[I,tab[J,K]])),tab=tab,cases=cases)
    M=out['models']
    assert all(np.array_equal(m['tab'],M['active']['tab']) for m in M.values())
    def test(x):
        y=effect(s[x]);z=x
        levels=[]
        while z.shape[1]>2:
            z=tab[z[:,::2],z[:,1::2]];levels.append(z[:3])
        balanced=f[z[:,0],z[:,1]]
        z=x[:,0]
        for v in x.T[1:-1]:z=tab[z,v]
        left=f[z,x[:,-1]];pairs=effect(f[x[:,::2],x[:,1::2]])
        assert np.array_equal(pairs,y)
        q=dict(balanced=balanced,left=left,pairs=pairs,given=y)
        return dict(x=x[:3],levels=levels,truth=bits[y[:3]],models={k:dict(error=(bits[v]!=bits[y]).mean(),pred=bits[v[:3]]) for k,v in q.items()})
    for size in (8,16,32):
        x,p=paths(rng,s,size,1024)
        out['tests'].append(dict(length=size,prob=p,positive=test(x),uniform=test(rng.integers(16,size=(4096,size)))))
    out['exact']=M['active']['exact'] and all(v['error']==0 for t in out['tests'] for k in ['positive','uniform'] for v in t[k]['models'].values())
    out['saving']=bool(out['exact'] and M['active']['probes']<=.75*M['random']['probes'])
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(17500,17520)],default=lambda x:x.tolist(),allow_nan=False))
