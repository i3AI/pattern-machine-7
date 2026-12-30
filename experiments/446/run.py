from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s444',here.parent/'444/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r446.inference import infer

def run(r):
    examples=[];loss=[]
    for i,j,k,n,x,y,a,b,z,law in prev.world(r['seed']):
        if i<3 or k not in (0,1,n-1):continue
        d=r['examples'][i*3+min(k,2)]
        v=d['models'][1]
        assert k==d['prior']['k'] and i==d['prior']['i']
        assert np.array_equal(x[0],v['x']) and np.array_equal(b,d['prior']['b'])
        m,g=map(np.array,(v['stored'],v['weights']))
        assert np.allclose(g@m.reshape(len(g),64),np.ravel(v['matrix']))
        for size in (2,16):
            est,p,q=infer(m,g,b,x[:size],y[:size])
            preds=x[32::2]@est
            loss.append(((preds-y[32::2])**2).mean((1,2)))
            examples.append(dict(visit=i,kind=j,block=k,size=size,x=x[32],target=y[32],pred=preds[:,0],
                observations=x[:size],seen=y[:size],prior=g,post=p,flat=q,components=x[32]@m,stale=x[32]@b))
    loss=np.stack(loss).reshape(9,3,2,8)
    scores=loss.mean(0)
    a=scores[2,0];b=scores[0,1];avg=scores.mean((0,1))
    tests=[a[4]<=.7*a[0],a[4]<=1.1*a[1]+.01,b[4]<=.7*b[1],b[4]<=.8*b[2],b[4]<=1.1*b[0]+.01,a[4]<=.8*a[3],b[4]<=.8*b[3]]
    return dict(seed=r['seed'],loss=loss,scores=scores,examples=examples,tests=tests,passes=all(tests),
                opportunity=a[1]<=.7*a[0] and b[1]>=1.25*b[0],fit=avg[4]<=.95*avg[5],weight=avg[4]<=.95*avg[6])
if __name__=='__main__':
    out=[run(r) for r in json.loads((here.parent/'445/results.json').read_text())]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
