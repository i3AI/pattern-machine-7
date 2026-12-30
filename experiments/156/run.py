from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'155/run.py'))
learn,add,cluster,canon,task=[a[k] for k in ('learn','add','cluster','canon','task')]
def filtered(c,all_levels):
    m=[np.arange(64)];c=c.copy();np.fill_diagonal(c,0)
    while len(c)>1:
        if all_levels:np.fill_diagonal(c,0)
        g=cluster(c)
        if g.max()+1==len(c):break
        add(m,g[np.unique(m[-1],return_inverse=True)[1]])
        A=np.eye(g.max()+1,dtype=int)[np.unique(canon(g),return_inverse=True)[1]]
        c=A.T@c@A
    return m
def run(seed,variable):
    r=np.random.default_rng(seed);perm=r.permutation(64);inv=np.argsort(perm)
    p=r.choice([.15,.65],64)
    if not variable:p[:]=.4
    u=r.integers(64);x=[perm[u]]
    for d,z in zip(r.integers(2,size=6144),r.random(6144)):
        if z>=p[perm[u]]:u=(2*u+d)%64
        x.append(perm[u])
    x=np.array(x);tr=x[:4097];te=x[4096:]
    m,_=learn(tr,64);c=np.bincount(tr[:-1]*64+tr[1:],minlength=4096).reshape(64,64)
    m.update(once=filtered(c,False),change=filtered(c,True),jump=[np.arange(64)],given=[canon(inv%2**j) for j in range(6,-1,-1)])
    P=c.copy();np.fill_diagonal(P,0);P=P/np.maximum(P.sum(1,keepdims=True),1);Q=P
    for h in range(6):
        add(m['jump'],cluster(Q));Q=Q@P
    def score(g):
        ts=[task(r,m,g) for _ in range(32)]
        return dict(example=ts[0],scores={k:np.mean([t['models'][k]['accuracy'] for t in ts]) for k in ts[0]['models']})
    tasks=[score(g) for g in m['given'][1:-1]]
    true=p+(1-p)*np.isin(inv,[0,63])*.5
    def timing(g):
        hits=np.bincount(g,weights=c.diagonal(),minlength=64)[g];n=np.bincount(g,weights=c.sum(1),minlength=64)[g]
        y=(hits+.5)/(n+1);q=y[te[:-1]]
        return dict(n=n,hits=hits,pred=y,groups=len(np.unique(g)),error=((q-true[te[:-1]])**2).mean(),observed=((q-(te[:-1]==te[1:]))**2).mean())
    return dict(stream=x,maps=m,true=true,tasks=tasks,mean={k:np.mean([t['scores'][k] for t in tasks]) for k in tasks[0]['scores']},timing={k:timing(v[min(1,len(v)-1)]) for k,v in dict(m,individual=[np.arange(64)]).items()})
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,uniform=run(i,False),variable=run(i,True)) for i in range(5800,5820)],default=lambda x:x.tolist(),allow_nan=False))
