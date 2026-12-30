from pathlib import Path
import importlib.util,json,numpy as np
from itertools import combinations
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s451',here.parent/'451/run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from pm7.integrated.r455.inspect import inspect,predictions
pairs=list(combinations(range(8),2))
methods=['Disagreement','Energy','Lower']
def run(r):
    log=[];examples=[];delta=0.
    for i,visit in enumerate(old.stream(r['seed'],np.array(r['initial']))):
        for k in (0,2,len(visit)-1):
            x,y=visit[k];x=np.column_stack([np.ones(64),x])
            e=r['examples'][len(log)]
            assert e['i']==i and e['k']==k and np.array_equal(e['truth'],y[:16])
            maps=np.array(e['options'])
            a=x[:16:2];b=y[:16:2];q=x[32::2];truth=y[32::2]
            orders=[inspect(maps,a,lambda j:b[j],m) for m in methods]
            ids=[pairs.index(tuple(sorted(v))) for v in orders]
            pp=predictions(maps,a,b,q,np.array(pairs))
            losses=((pp-truth)**2).mean((1,2));best=int(losses.argmin())
            refs=[q@maps.mean(0),predictions(maps,a,b,q,np.arange(8)[None])[0],
                  predictions(maps,x,y,q,np.arange(16)[None])[0]]
            pred=np.stack([*pp[ids],pp[best],*refs])
            errors=((pred-truth)**2).mean((1,2))
            delta=max(delta,abs(errors[-1]-r['log'][i][k][0]))
            log.append([*errors,losses.mean()])
            examples.append(dict(i=i,k=k,options=maps,orders=orders,inputs=a,outputs=b,
               x=q[0],target=truth[0],pred=pred[:,0],pairs=pp[:,0],best=best,errors=losses))
    assert delta<1e-9
    l=np.array(log).reshape(8,3,8)
    groups=np.stack([l[:4:2].mean((0,1)),l[1:4:2].mean((0,1)),l[4:].mean((0,1))])
    avg=groups.mean(0)
    tests=[avg[0]<=.9*avg[7],avg[0]<=.95*avg[1],avg[0]<=.95*avg[2],*(groups[:,0]<=1.1*groups[:,7]+.01)]
    return dict(seed=r['seed'],delta=delta,log=l,groups=groups,avg=avg,examples=examples,tests=tests,passes=all(tests),viable=avg[3]<=.9*avg[7])
if __name__=='__main__':
    out=[run(r) for r in json.loads((here.parent/'452/results.json').read_text())]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
