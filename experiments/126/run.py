import numpy as np,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'123/run.py'))
groups,pool,prob=[alg[k] for k in ('groups','pool','prob')]
def decoder(S,N):
    g=groups(S,N)
    return prob(pool(S,g,g))[g[:,None],g]
def run(seed):
    r=np.random.default_rng(seed);t=r.permutation(np.array([[0,0,1,1],[0,1,0,1],[0,1,1,0]]))
    while True:
        f=r.permutation([0,1]*4)
        if all((f!=f[np.arange(8)^k]).any() for k in (1,2,4)):break
    a,b=r.permutation(3)[:2];keys=r.integers(4,size=768)
    local=np.zeros((3,2,4,4));history=np.zeros(3,int);real=history.copy()
    names=['recent','cumulative','locked','informed','true','idealRecent','raw']
    tables={k:np.zeros((2,64,64) if k=='raw' else (2,8,8)) for k in names}
    costs={k:np.zeros((32,3)) for k in names};mem=dict.fromkeys(names,0)
    events=[];raw=0
    for j,u in enumerate(keys):
        src=b if 384<=j<576 else a
        codes=np.array([groups(S,N) for S,N in local]);codes^=codes[:,0:1].copy()
        history=(history*2+codes[:,u])%64;real=(real*2+t[:,u])%64;raw=(raw*4+u)%4096
        yy=f[real>>3]^f[real%8];y=yy[src];differ=bool(yy[a]!=yy[b])
        ev=dict(beat=j+1,source=src,truth=y,diff=differ,models={},codes=codes,options=history,actual=real)
        pending={}
        for k,(S,N) in tables.items():
            h=real if k in ('true','idealRecent') else history
            c=int(costs[k].sum(0).argmin())
            if k in ('true','informed'):c=int(src)
            if k=='locked':
                if j==384:locked=c
                if j>=384:c=locked
            m=mem[k]=raw if k=='raw' else (2*mem[k]+h[c]%2)%64
            n=len(S);ij=divmod(m,n)
            if j<5:continue
            p=decoder(S,N)
            ev['models'][k]=dict(input=m,choice=c if k!='raw' else -1,output=p[ij])
            pending[k]=(ij,p[h>>3,h%8] if k!='raw' else None)
        if j>=5:
            val=y^(r.random()<.15);ev['report']=val;events.append(ev)
            for k,(ij,pp) in pending.items():
                S,N=tables[k];S[ij]+=2*val-1;N[ij]+=1
                if pp is not None:
                    loss=-np.log2(.15+.7*(pp if val else 1-pp))
                    if k=='cumulative':costs[k][0]+=loss
                    else:costs[k][j%32]=loss
        if j:
            v=keys[j-1];read=t[:,v]^t[:,u]^(r.random(3)<.15)
            ev['drum']=dict(pair=[v,u],target=t[:,v]^t[:,u],pred=[prob(pool(S,g,g))[g[v],g[u]] for (S,N),g in zip(local,codes)],reading=read)
            local[:,0,v,u]+=2*read-1;local[:,1,v,u]+=1
    stats={}
    for name,start,end in [('initial',288,384),('change',384,416),('second',480,576),('back',576,608),('return',672,768),('all',5,768)]:
        rows=[e for e in events if start<e['beat']<=end];diff=[e for e in rows if e['diff']]
        stats[name]=dict(count=len(diff),models={k:dict(error=np.mean([(e['models'][k]['output']-e['truth'])**2 for e in rows]),disagree=np.mean([(e['models'][k]['output']-e['truth'])**2 for e in diff]),accuracy=np.mean([e['models'][k]['choice']==e['source'] for e in rows])) for k in names})
    return dict(seed=seed,keys=keys,classes=t,families=f,events=events,stats=stats)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(2800,2820)],default=lambda a:a.tolist(),allow_nan=False))
