from pathlib import Path
import sys,json,copy,importlib.util
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous',here.parent/'486/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r487.sensing import Core,assess
ages=[2048,32768]
def replay():
    s,m,d=map(np.stack,zip(*(prev.world(k) for k in prev.seeds)))
    x=np.where(m,s,np.nan);unit=Core(16);keys=[];forecasts=[]
    slots=np.full((16,2048),-1);rows=np.arange(16)
    for i in range(32768):
        if i>=4:
            j=np.full(16,i-4) if i-4<2048 else d[:,i-4]
            z=rows[j<2048];slots[z,j[z]]=i-4
        h,p,_=unit.step(x[:,i]);keys.append(h);forecasts.append(p)
        if i+1 not in ages:continue
        clone=copy.deepcopy(unit)
        H,F,B=[np.stack(z,1) for z in zip(*(clone.step(v) for v in x[:,32768:].transpose(1,0,2)))]
        log=[];a=np.stack(keys,1);b=np.stack(forecasts,1)
        for k in rows:
            ix=slots[k,slots[k]>=0]
            log.append((a[k,ix],b[k,ix],x[k,ix],x[k,ix+1],H[k,::4],F[k,::4],s[k,32768::4],s[k,32769::4]))
        yield log,F,B
def measures(rows):
    v=np.array([[q['loss'] for q in r['scores']] for r in rows])
    l=v.reshape(16,2,2,2,13,8).mean((2,5))
    idx=np.random.default_rng([487,2]).integers(0,16,(50000,16))
    def summary(d):
        g=np.concatenate([d,d.mean(2,keepdims=True)],2)
        mu=g.mean(0)
        interval=np.quantile(g[idx].mean(1),[.025,.975],axis=0)
        return np.stack([mu,*interval,(g>0).sum(0),g.min(0)],-1)
    return dict(error=l.mean(0),against=summary(l-l[:,:,:,:1]),saving=summary(l[:,:,:,7:8]-l))
if __name__=='__main__':
    rows=[dict(seed=k,scores=[]) for k in prev.seeds]
    for age,(log,F,B) in zip(ages,replay()):
        for r,z in zip(rows,log):r['scores'].append(assess(*z))
        print(age,flush=True)
    for row in rows:
        v=np.array(row['scores'][1]['loss']).mean((0,2))
        row.update(choice=bool(v[0]<v[2]),evidence=bool(v[0]<v[7]))
    for name,obj in [('results',rows),('estimates',measures(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda x:x.tolist(),allow_nan=False))
