import importlib.util,json
import numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'040/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def run(seed):
    rng=np.random.default_rng(seed)
    n=2043
    perm=rng.permutation(n)
    true=np.zeros((n,2),int)
    true[:3]=np.arange(3)[:,None]
    start=3
    for h in range(1,9):
        layer=np.arange(start,start+4*2**h).reshape(-1,2,2)
        for s,d in enumerate(layer):
            for light in [0,1]:
                true[d[light],s>>(h-1)]=light+1 if h==1 else rng.permutation(prev[s%(2**(h-1)),light])
        prev=layer
        start+=layer.size
    actual=np.empty_like(true)
    actual[perm]=perm[true]
    e=np.full_like(actual,-1)
    for k in rng.permutation(2*n):
        i,a=divmod(k,2)
        assert e[i,a]<0
        e[i,a]=actual[i,a]
    assert np.array_equal(e,actual)
    track=perm[layer].reshape(-1,2)
    flip=rng.integers(2,size=512)
    train,test=[track[np.arange(512),j] for j in (flip,1-flip)]
    seq=np.arange(256).repeat(2)
    light=np.tile([0,1],256)
    reward=rng.integers(2,size=512)
    paths=[np.stack([train,test],1)]
    for k in range(7,-1,-1):
        paths.append(e[paths[-1],((seq>>k)&1)[:,None]])
        assert np.all((paths[-1][:,0]==paths[-1][:,1])==(k==0))
    assert np.array_equal(paths[-1][:,0],perm[light+1])
    table=m.paths(e,8)
    assert np.array_equal(table[train],table[test])
    assert ((table[test]!=perm[0]).sum(1)==1).all()
    reachable=[frozenset([i]) for i in range(n)]
    terminal=np.arange(n)
    string=np.zeros(n,int)
    for h in range(8):
        reachable=[reachable[l]|reachable[r] for l,r in e]
        side=(terminal[e[:,0]]==perm[0]).astype(int)
        nxt=e[np.arange(n),side]
        terminal=terminal[nxt]
        string=np.where(terminal==perm[0],0,string[nxt]+(side<<h))
    assert np.array_equal(string[test],seq)
    ids={}
    reach=np.array([ids.setdefault(x,len(ids)) for x in reachable])
    methods={str(h):m.group(e,h) for h in (1,7,8)}
    methods.update(reach=reach,list=m.intern(table),path=m.intern(np.stack([string,terminal],1)))
    assert len(np.unique(np.stack([methods['8'],methods['list']],1),axis=0))==len(np.unique(methods['8']))==len(np.unique(methods['list']))
    demo=np.arange(0,512,33)
    examples=[dict(actions=f'{seq[j]:08b}',trace=np.stack(paths)[:,j].tolist(),color=int(light[j]),reward=int(reward[j]),first=e[test[j]].tolist()) for j in demo]
    stats={}
    for name,c in methods.items():
        count=np.bincount(c[train],minlength=n)
        out=dict(groups=len(np.unique(c[test])),split=(c[train]!=c[test]).mean(),keys=np.stack([c[train],c[test]],1)[demo].tolist())
        for kind,y in [('color',light),('reward',reward)]:
            q=np.divide(np.bincount(c[train],weights=y,minlength=n),count,out=np.full(n,.5),where=count>0)[c[test]]
            d=abs(q-y)
            out[kind]=dict(error=(d*d).mean(),acc=((d<.5)+.5*(d==.5)).mean(),demo=q[demo].tolist())
        stats[name]=out
    return dict(seed=seed,blank=int(perm[0]),examples=examples,stats=stats)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(780,800)]))
