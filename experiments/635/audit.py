import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.635.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
def check(r):
    k=r['k'];stream=m.source(k);A,order=next(stream);eq(order,r['order'])
    samples={v['t']:v for v in r['samples']}
    losses=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    tr=np.array(r['trace']);u=m.Context();age=100;priors={}
    rng=np.random.default_rng([635,1,k])
    for t,(j,a,y,d,rule,flip,idx,c) in enumerate(stream):
        age=0 if flip else age+1
        assert d==order[rule,c] and sorted(idx)==list(range(196))
        assert j in (range(48) if t<2048 else range(48,88) if t<3072 else range(88,112))
        X=m.old.patch(a)@A
        if t in samples or t+64 in samples:
            rows=[]
            for cmd in range(8):
                _,p,_=u.issue(X,cmd,idx[:2],np.zeros(2),rule)
                rows.append(p)
            priors[t]=np.stack(rows,1)
        if t>=1536:
            i=t-1536;goal=rng.choice([-1,1],2);target=m.old.roll(a,goal)
            v=tr[i];eq(v[:5],[rule,c,int(age<8),*goal]);choices=v[5:]
            assert choices[6]==rng.integers(64)
            steps=np.array(m.old.moves)[order[rule,choices//8]]+np.array(m.old.moves)[order[rule,choices%8]]
            eq(losses[i,1],(steps==goal).all(1))
            actual=np.stack([m.old.roll(a,b) for b in steps])
            eq(losses[i,0],((actual-target)**2).mean((1,2)))
            if t in samples:
                item=samples[t];eq(item['a'],a);eq(item['target'],target);eq(item['out'],actual);eq(item['choices'],choices)
                v=priors[t];eq(item['p'],v[0])
                truth=np.stack([m.old.roll(a,np.array(m.old.moves)[d]) for d in order[rule]])
                for h,p in enumerate([v[0],v[0],v[2],v[4],v[5],priors[t-64][0],v[0],v[6],None]):
                    if p is not None:
                        W=p@u.low.W[:,:,0]
                        first=(W@X.T).reshape(8,14,14)
                        second=np.stack([W@(m.old.patch(x)@A).T for x in first]).reshape(64,14,14)
                    else:
                        first=truth
                        second=np.stack([m.old.roll(x,np.array(m.old.moves)[d]) for x in first for d in order[rule]])
                    b=choices[h]
                    eq(item['first'][h],first[b//8]);eq(item['pred'][h],second[b])
                    eq(losses[i,2,h],np.square(first-truth).mean())
                    err=((second-target)**2).mean((1,2))
                    if h==1:
                        e=((first-target)**2).mean((1,2));eq(e[b//8],min(e));eq(err[b],err.reshape(8,8)[b//8].min())
                    elif h!=6:eq(err[b],min(err))
        u.update(X,y.ravel(),c,rule)
    for i,ix in enumerate(m.groups(tr)):
        for h,name in enumerate(['cost','hit','error']):eq(losses[ix,h].mean(0),r[name][i])
        if i<4:assert r['samples'][2*i+1]['t']==1536+ix[np.argmax(losses[ix,0,0]-losses[ix,0,4])]
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([635,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

