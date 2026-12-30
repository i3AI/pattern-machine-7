from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r468.belief import Belief
names=['Joint','Local','One','Broken','Window','Told']
def load(n):return json.loads((here.parent/str(n)/'results.json').read_text())
def score(means,j):
    return [means[3,j]<=.75*means[3,1],means[3,j]<=.80*means[3,3],means[1,j]<=.90*means[1,1],
            means[1,j]<=.75*means[1,4],means[5,j]<=1.10*means[5,1]+.01,means[4,j]<=1.15*means[4,1]+.01]
def run(r,b):
    assert r['seed']==b['seed']
    bank=np.array(b['saved']);x,y=np.array(r['x']),np.array(r['y'])
    readers=[Belief(bank),Belief([]),Belief(bank,1),Belief(np.roll(bank,(-3,-3),axis=(1,2)))]
    pred=[];trace=[]
    for u,t in zip(x,y):
        pred.append([m.predict(u) for m in readers])
        trace.append([m.observe(t) for m in readers])
    pred=np.concatenate([np.array(pred),np.array(r['pred'])[:,3:]],axis=1)
    loss=((pred-y[:,None])**2).mean(2)
    order=np.array(r['order']);dur=np.array(r['durations']);starts=np.cumsum(dur)[:-1]
    near=starts[:,None]+np.arange(1,8)
    stable=np.concatenate([np.arange(t+16,t+n) for t,n in zip(starts,dur[1:])])
    windows=[np.arange(48),np.arange(48,len(x)),starts,near[order<3].ravel(),near[order==3].ravel(),stable]
    means=np.stack([loss[i].mean(0) for i in windows])
    assert np.allclose(means[:,4:],np.array(r['means'])[:,3:])
    return dict(seed=r['seed'],x=x,y=y,pred=pred,trace=trace,order=order,durations=dur,means=means,
        tests=score(means,0),passes=all(score(means,0)),single=all(score(means,2)),advantage=means[1,0]<=.90*means[1,2],
        tie=means[1,2]<=1.10*means[1,0],early=loss[near].mean(1))
if __name__=='__main__':
    rows=[run(r,b) for r,b in zip(load(467),load(466))]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
