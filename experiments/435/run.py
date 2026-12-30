import sys,json,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'434')]
import importlib.util
spec=importlib.util.spec_from_file_location('baseline434',here.parent/'434/run.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
from pm7.integrated.r435.network import Lifetime

def run(old):
    seed=old['seed'];initial,visits,_=base.stream(seed);net=Lifetime(initial)
    logs=[];examples=[];scores=[];early=[];weights=[];delta=0
    prior=np.array(old['log'])[:,2:]
    for j,visit in enumerate(visits):
        loss=[];gain=[]
        for i,y in enumerate(visit):
            out,t,w,ref,d=net.trial(y,i in (0,128,len(visit)-1))
            delta=max(delta,float(np.max(abs(ref-prior[len(logs)]))))
            err=((out-t)**2).mean((2,3)).T
            logs.append([j,i,*err.ravel(),*w.mean(1)])
            loss.append(err);gain.append(w)
            if d:examples.append(dict(visit=j,t=i,**d))
        scores.append(np.mean(loss[-128:],0));early.append(np.mean(loss[:16],0))
        weights.append(np.mean(gain[-128:],(0,2)))
    assert delta<1e-10
    s=np.array(scores)[2:];l=s[:,2]
    viable=any(np.minimum(l[:,2],l[:,6])<=.95*l[:,1])
    gates=[any((l[:,0]<=.95*l[:,1])&(l[:,0]<=.97*l[:,3])),np.all(s[:,:,0]<=1.02*s[:,:,1]),all(l[:,4]<=1.05*l[:,1])]
    both=any(s[:,1,0]<=.98*np.minimum(s[:,1,1],s[:,1,2]))
    credit=any(l[:,0]<=.97*l[:,7]) and all(l[:,0]<=1.02*l[:,7])
    return dict(seed=seed,log=logs,examples=examples,score=scores,early=early,weight=weights,delta=delta,viable=bool(viable),gates=gates,passes=bool(all(gates)),both=bool(both),credit=bool(credit))
if __name__=='__main__':
    rows=[run(o) for o in json.loads((here.parent/'434/results.json').read_text())]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
