from pathlib import Path
import numpy as np,sys,json,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.consolidate_v1 import Consolidate
from pm7.online_spatial_v1 import history,neighbors
base=runpy.run_path(str(here.parent/'316/run.py'))
names=['validate','clock','slow','immediate']
def run(seed):
    # Run the original harness for Immediate and the four unchanged controls.
    old=base['run'](seed)
    rng=np.random.default_rng(seed)
    nets=[Consolidate(k) for k in names[:3]]
    row=dict(seed=seed,states=[],windows={},examples=[],admissions=[[],[],[]])
    for n in (24,72):
        z,ev,age,l=base['field'](rng,n)
        x=neighbors(z[:-1]);y=z[1:];h=history(x);v=history(y[:,:,None])
        def snapshot():
            weights=[net.bank.maps()[:,:,0] for net in nets]+[old['states'][len(row['states'])]['weights']]
            dist=[np.linalg.norm(w[:,None]-base['truth'][None],axis=2).min(0) for w in weights]
            row['states'].append(dict(weights=weights,dist=dist))
        pred=np.empty((len(y),3,n))
        ends=np.searchsorted(ev,[60,120,140])
        for a in range(0,len(y),12):
            if n==24 and ((ends>=a)&(ends<a+12)).any():snapshot()
            b=min(a+12,len(y));sl=slice(a,b)
            for m,net in enumerate(nets):
                pred[sl,m]=net.predict(x[sl],h[sl],v[sl])
            if a==24:
                assert np.array_equal(h[a],x[a-4:a].transpose(1,0,2))
                assert np.array_equal(v[a,:,:,0],y[a-4:a].T)
            if b-a==12:
                clock=False
                for m,net in enumerate(nets):
                    pick=net.block(x[sl],y[sl],clock)
                    if m==0:clock=pick>=0
                    if m==1:assert (pick>=0)==clock and net.bank.size==nets[0].bank.size
                    if pick>=0:row['admissions'][m].append([n,b,pick])
        loss=((pred-y[:,None])**2).mean(2)
        windows=[('motion',30,60),('sign',90,120),('return',120,130),('mixed',170,200)] if n==24 else [('expand',0,5)]
        for name,u,b in windows:
            mask=(ev>=u)&(ev<b)
            row['windows'][name]={k:np.r_[loss[mask&m].mean(0),old['windows'][name][k]] for k,m in [('late',age>=4),('early',age<4),('full',age>=0)]}
            i=np.flatnonzero(mask&(age==5))[0]
            e=old['examples'][len(row['examples'])]
            assert np.array_equal(z[i],e['x']) and np.array_equal(y[i],e['target'])
            row['examples'].append(dict(e,pred=np.concatenate((pred[i],e['pred']))))
        snapshot()
    row['fallback']=nets[1].fallback
    scores={};avg=[]
    for i,k in enumerate(names):
        discovery=all(max(row['states'][j]['dist'][i])<=.2 for j in (1,4))
        test=all(w['late'][i]<=min(1.5*w['late'][4]+.002,.75*w['late'][5],.75*w['late'][7],.85*w['late'][6] if tag in ('mixed','expand') else np.inf) for tag,w in row['windows'].items())
        scores[k]=dict(discovery=discovery,test=test,passes=discovery and test)
        avg.append(np.mean([row['windows'][tag]['late'][i] for tag in ('sign','mixed','expand')]))
    assert scores['immediate']['test']==old['passes'] and scores['immediate']['discovery']==old['discovery']
    row.update(scores=scores,advantage=avg[0]<=.8*min(avg[1:3]))
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(31700,31720)],default=lambda x:x.tolist(),allow_nan=False))
