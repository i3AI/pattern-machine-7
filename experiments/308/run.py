import numpy as np,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.bank_v1 import Bank,ridge
names=['grow','static','fixed','single','identity','local']
def rules(rng):
    w=np.linalg.qr(rng.normal(size=(4,6,6)))[0]
    w[2:]*=np.array([.4,.55,.7,.85,1,1.15])
    return w

def run(seed):
    rng=np.random.default_rng(seed);w=rules(rng)
    banks=[Bank(k) for k in names[:-1]]
    counts=np.zeros((5,4,8),int)
    traces=[[] for _ in banks]
    def train(pair):
        for _ in range(80):
            for a in rng.permutation(pair):
                x=rng.uniform(-1,1,(16,6));y=x@w[a]+rng.normal(0,.03,x.shape)
                for m,b in enumerate(banks):
                    j=b.learn(x,y,a if m==4 else None)
                    counts[m,a,j]+=1
                    traces[m].append((j,x,y))
    def task(path,n):
        demos=[]
        x=rng.uniform(-1,1,(n,6));y=x.copy()
        for a in path:
            h=rng.uniform(-1,1,(n,2,6))
            demos.append((a,h,h@w[a]+rng.normal(0,.03,h.shape)))
            y=y@w[a]
        if len(path)==2:assert np.allclose(y,x@(w[path[0]]@w[path[1]]))
        return x,demos,y+rng.normal(0,.03,y.shape)
    def probe(tasks):
        saved=[b.maps() for b in banks]
        scores={};examples={}
        for x,demos,y in tasks:
            tag=''.join('ABCD'[a] for a,_,_ in demos)
            pred=np.tile(x[:,None],(1,6,1));steps=[]
            for a,h,v in demos:
                maps=np.stack([b.select(h,v,a if m==4 else None) for m,b in enumerate(banks)]+[ridge(h,v)],axis=1)
                pred=(pred[:,:,None]@maps)[:,:,0]
                steps.append(dict(x=h[0],y=v[0],maps=maps[0],pred=pred[0]))
            scores[tag]=((pred-y[:,None])**2).mean((0,2))
            examples[tag]=dict(input=x[0],steps=steps,target=y[0])
        assert all(np.array_equal(b.maps(),s) for b,s in zip(banks,saved))
        return scores,examples
    train([0,1])
    initial=[task([a],64) for a in range(2)]
    before,_=probe(initial)
    train([2,3])
    assert (counts.sum(2)==80).all()
    for m,b in enumerate(banks):
        for j,op in enumerate(b.maps()):
            u=[(x,y) for k,x,y in traces[m] if k==j]
            assert np.allclose(op,ridge(*[np.concatenate(q) for q in zip(*u)]))
    after,examples=probe(initial+[task([a],64) for a in [2,3]])
    paths=[(i,j) for i in range(4) for j in range(4) if i//2!=j//2]
    assert len(paths)==8
    compound,extra=probe([task(p,32) for p in paths])
    examples.update(extra)
    a,b,c=[np.stack(list(q.values())) for q in (before,after,compound)]
    avg=c.mean(0)
    ok=(b.max(0)<=.004)&(b[:2].mean(0)<=1.2*a.mean(0)+.0005)&(c<=2*c[:,4:5]+.002).all(0)&(avg<=.25*min(avg[3],avg[5]))
    return dict(seed=seed,before=before,after=after,compound=compound,examples=examples,counts=counts,sizes=[b.size for b in banks],passes=dict(zip(names,ok)),advantage=avg[0]<=.5*avg[1])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(30800,30820)],default=lambda x:x.tolist(),allow_nan=False))
