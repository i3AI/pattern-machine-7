from pathlib import Path
import importlib.util,json
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'043/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def run(seed):
    rng=np.random.default_rng(seed)
    rule=np.r_[m.rule(rng),m.rule(rng)]
    trigger=int(rng.integers(8))
    x,z,r=rng.integers([16,8,8],size=(9216,3)).T
    flip=z==trigger
    y=rule[x]^flip
    val=slice(4096,5120)
    test=slice(5120,None)
    demo=np.r_[np.flatnonzero(flip[test])[:3],np.flatnonzero(~flip[test])[:3]]+5120
    out=dict(seed=seed,trigger=trigger,rows=x[demo].tolist(),base=rule[x[demo]].tolist(),actual=y[demo].tolist())
    for kind,detail in [('noise',r),('clue',z)]:
        truth=(.125+.75*rule[x]) if kind=='noise' else y
        results=[]
        for n in [256,4096]:
            models=[]
            for ids,size in [(x,16),(8*x+detail,128)]:
                count=np.bincount(ids[:n],minlength=size)
                yes=np.bincount(ids[:n],weights=y[:n],minlength=size)
                q=(yes+.5)/(count+1)
                p=q[ids]
                loss=(p-y)**2
                hits=np.where(p==.5,.5,(p>.5)==y)
                pre=np.zeros((size,2))
                online=0.
                for j,b in zip(ids[:n],y[:n]):
                    online+=((pre[j,1]+.5)/(pre[j].sum()+1)-b)**2
                    pre[j,b]+=1
                assert np.array_equal(pre[:,1],yes)
                models.append(dict(seen=int((count>0).sum()),online=online/n,train=loss[:n].mean(),valid=loss[val].mean(),
                    error=loss[test].mean(),excess=((p[test]-truth[test])**2).mean(),acc=hits[test].mean(),
                    flips=hits[test][flip[test]].mean(),examples=p[demo].tolist()))
            small,large=models
            gain=small['valid']-large['valid']
            results.append(dict(gain=gain,trainGain=small['train']-large['train'],accept=bool(gain<=.02),absolute=bool(small['valid']<=.02),
                small=small,large=large,selected=small if gain<=.02 else large))
        out[kind]=dict(detail=detail[demo].tolist(),truth=truth[demo].tolist(),results=results)
    assert all(all(a['small'][field]==b['small'][field] for field in a['small'] if field!='excess') for a,b in zip(out['clue']['results'],out['noise']['results']))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(860,880)]))
