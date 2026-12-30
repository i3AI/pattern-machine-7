from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
cluster=runpy.run_path(str(here.parent/'155/run.py'))['cluster']
def prob(c):
    total=c.sum(2,keepdims=True)
    return np.where(total>0,c/np.maximum(total,1),c.sum(0)/np.maximum(c.sum((0,2))[:,None],1))
def pool(c,g):
    out=np.zeros((g.max()+1,2,c.shape[2]))
    np.add.at(out,g,c);return out
def compress(c,g):
    return pool(c.transpose(2,1,0),g).transpose(2,1,0)
def learn(c):
    maps=[np.arange(64)];sizes=[]
    for h in range(6):
        n=len(c);sizes.append(n)
        g=cluster(prob(c).reshape(n,-1));maps.append(g[maps[-1]])
        if g.max()+1==n:break
        c=compress(pool(c,g),g)
    return (maps+[maps[-1]]*6)[:7],sizes
def plan(c,maps,true,goals):
    v=actual=goals;steps=[]
    for before,g in zip(maps,maps[1:]):
        p=prob(pool(compress(c,before),g))
        src,col,dest=np.nonzero(p)
        q=np.zeros((len(v),len(p),2))
        for i,a,j in zip(src,col,dest):q[:,i,a]+=p[i,a,j]*v[:,j]
        act=q.argmax(2);v=q.max(2)
        real=(actual@true.reshape(-1,64).T).reshape(len(v),64,2)
        actual=np.take_along_axis(real,act[:,g,None],axis=2)[:,:,0]
        full=compress(true,before)
        closure=max(np.abs(full[g==j,None]-full[g==j][None]).sum(3).max()/2 for j in range(len(p)))
        src,col,dest=np.nonzero(p)
        steps.append(dict(groups=len(p),actions=2*len(p),terms=len(src),edges=np.stack([src,col,dest,p[src,col,dest]],1),closure=closure,q=q[:3],actual=actual[:3],reward=actual.mean(),error=abs(v[:,g]-actual).mean()))
    return dict(maps=maps,steps=steps,actions=sum(s['actions'] for s in steps),terms=sum(s['terms'] for s in steps),reward=actual.mean())
def run(seed):
    r=np.random.default_rng(seed);p=r.permutation(64);inv=np.argsort(p)
    true=np.zeros((64,2,64))
    for u in range(64):
        for a in [0,1]:
            for e in [0,1]:true[p[u],a,p[(u*2)%64+((u%2)^a^e)]]=[.8,.2][e]
    actions=r.integers(2,size=8192);x=[r.integers(64)]
    for a,e in zip(actions,r.random(len(actions))<.2):
        u=inv[x[-1]];x.append(p[(u*2)%64+((u%2)^a^int(e))])
    c=np.zeros_like(true);np.add.at(c,(x[:-1],actions,x[1:]),1)
    maps,sizes=learn(c);sh=r.permutation(64);goals=r.random((256,64));raw=[np.arange(64)]*7
    sets=dict(raw=raw,first=maps[:1]+[maps[1]]*6,repeat=maps,random=maps[:1]+[g[sh] for g in maps[1:]],given=maps[:1]+[inv%2**max(6-i,1) for i in range(1,7)],oracle=raw)
    models={k:plan(true if k=='oracle' else c,g,true,goals) for k,g in sets.items()}
    for m in models.values():
        m['regret']=models['oracle']['reward']-m['reward']
        for t,o in zip(m['steps'],models['oracle']['steps']):t['regret']=o['reward']-t['reward']
    return dict(seed=seed,sizes=sizes,goals=goals[:3],stream=x,actions=actions,models=models)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6500,6520)],default=lambda x:x.tolist(),allow_nan=False))
