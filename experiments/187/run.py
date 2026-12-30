from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'186/run.py'))
cluster,refine=a['cluster'],a['refine']
def partitions(P):
    n=len(P);i=np.arange(n);selfp=P[i,:,i];others=P.copy();others[i,:,i]=0
    def group(x):return cluster(abs(x[:,None]-x[None,:]).sum(-1).max(-1)/2)
    stay=cluster(abs(selfp[:,None]-selfp[None,:]).max(-1))
    sort=group(np.sort(P,axis=2));marked=group(np.concatenate((selfp[:,:,None],np.sort(others,axis=2)),axis=2))
    pred=[np.eye(marked.max()+1)[marked]]
    for _ in range(6):pred.append(P[:,1]@pred[-1])
    direct=group(np.stack(pred,1));m,sizes=refine(P,marked)
    return dict(full=i,sorted=sort,stay=stay,marked=marked,direct=direct,simple=refine(P,stay)[0],refined=m,distance=None),sizes
def run(seed):
    args=a['world'](seed);out,true,phys,d,u,z,c,test,support=args
    maps,out['sizes']=partitions(a['trans'](c,u))
    return a['score'](*args,maps)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(8900,8920)],default=lambda x:x.tolist(),allow_nan=False))
