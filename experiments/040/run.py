from pathlib import Path
import numpy as np,json
def intern(x):
    return np.unique(x,axis=0,return_inverse=True)[1]
def group(edges,h,unique=False):
    n=len(edges)
    if not unique:
        edges=np.vstack([np.where(edges<0,n,edges),[n,n]])
    c=np.arange(len(edges))
    for _ in range(h):
        pair=c[edges]
        missing=edges<0
        pair[missing]=-1-np.arange(missing.sum()) if unique else -1
        c=intern(pair)
    return c[:n]
def paths(edges,h):
    # Keep the unknown terminal absorbing.
    x=np.arange(len(edges))[:,None]
    for _ in range(h):
        x=np.where(x[:,:,None]<0,-1,edges[x]).reshape(len(edges),-1)
    return x
def run(seed):
    rng=np.random.default_rng(seed)
    H=8
    n=3+4*(2**(H+1)-2)
    perm=rng.permutation(n)
    edges=np.zeros((n,2),int)
    edges[:3]=np.arange(3)[:,None]
    start=3
    for h in range(1,H+1):
        layer=np.arange(start,start+4*2**h).reshape(2**h,2,2)
        for s,d in enumerate(layer):
            target=np.array([1,2]) if h==1 else last[s%(2**(h-1)),[0,1],rng.integers(2,size=2)]
            edges[d,s>>(h-1)]=target[:,None]
        last=layer
        start+=layer.size
    true=np.empty_like(edges)
    true[perm]=perm[edges]
    color=np.tile([0,1],256)
    which=rng.integers(2,size=len(color))
    pairs=perm[last.reshape(-1,2)]
    train,test=[pairs[np.arange(len(color)),s] for s in [which,1-which]]
    seq=np.arange(256).repeat(2)
    full=paths(true,H)
    assert (full[test,seq]==perm[color+1]).all() and ((full[test]!=perm[0]).sum(1)==1).all()
    sample=rng.choice(256,8,replace=False)
    out=dict(seed=seed,sample=sample.tolist(),terminals=perm[:3].tolist(),runs=[])
    for complete in [True,False]:
        draw=rng.permutation(2*n) if complete else rng.integers(n*2,size=6*n)
        e=np.full_like(true,-1)
        hits=0
        for k in draw:
            s,a=divmod(k,2)
            hits+=int(e[s,a]>=0)
            e[s,a]=true[s,a]
        table=paths(e,H)
        code=group(e,H)
        enum=intern(table)
        assert len(np.unique(np.stack([code,enum],1),axis=0))==len(np.unique(code))==len(np.unique(enum))
        correct=table[test,seq]==perm[color+1]
        pick=np.array([0,1,2,3,2*sample[0],2*sample[0]+1,correct.argmin()])
        stats={}
        for name,c in [('repeat',code),('list',enum),('sample',intern(table[:,sample])),('private',group(e,H,True))]:
            count=np.bincount(c[train],minlength=n)
            green=np.bincount(c[train],weights=color,minlength=n)
            q=np.divide(green,count,out=np.full(n,.5),where=count>0)[c[test]]
            diff=np.abs(q-color)
            stats[name]=dict(error=(diff**2).mean(),acc=((diff<.5)+.5*(diff==.5)).mean(),groups=len(np.unique(c)),
                split=(c[test]!=c[train]).mean(),merge=(c[test][::2]==c[test][1::2]).mean(),
                examples=np.stack([c[train],c[test],q],1)[pick].tolist())
        examples=[]
        for i in pick:
            path=[int(test[i])]
            for a in f'{seq[i]:08b}':
                path.append(int(e[path[-1],int(a)]) if path[-1]>=0 else -1)
            examples.append(dict(train=int(train[i]),path=path,actions=f'{seq[i]:08b}',color=int(color[i]),truth=int(perm[color[i]+1]),first=true[test[i]].tolist(),observed=e[test[i]].tolist()))
        out['runs'].append(dict(coverage=(e>=0).mean(),online=hits/len(draw),decisive=correct.mean(),stats=stats,examples=examples))
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(760,780)]))
