from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'201/run.py'))
x=a['x'];pool=a['pool'];norm=a['norm']
def proposals(data,m):
    tables=[[pool(D,m) for D in data[h]] for h in a['lags']]
    def score(h,g):
        H=np.eye(g.max()+1)[g];loss=[]
        for T,V in tables:
            pred=norm(np.stack([H.T@v for v in T.transpose(1,0,2)],1))[g]
            err=pred-norm(V);loss.append(((err[:,1]-err[:,0])**2).sum(1).mean())
        cost=.001*np.log2(H.shape[1])
        return dict(h=h,n=H.shape[1],loss=np.mean(loss),cost=cost,score=cost+np.mean(loss),mapping=g[m],valid=bool(1<H.shape[1]<len(g)))
    rows=[score(h,a['identity'](norm(T))) for h,(T,V) in zip(a['lags'],tables)]
    same=score(0,np.arange(m.max()+1))
    best=min([same]+[v for v in rows if v['valid']],key=lambda t:t['score'])
    return dict(rows=rows+[same],chosen=best['h']),best
def run(seed):
    data,demo=a['stream'](seed);m=x;trace=[];active=[]
    for _ in range(4):
        t,v=proposals(data,m);trace.append(t)
        if not t['chosen']:break
        m=v['mapping'];active.append(m)
    orig,old=a['chain'](data);direct=[]
    for t in sorted(trace[0]['rows'],key=lambda t:t['score']):
        if t['valid'] and not any(np.array_equal(t['mapping'],g) for g in direct):direct.append(t['mapping'])
    out=dict(seed=seed,demo=demo,trace=trace,original=old,models={})
    for k,seq in dict(active=active,single=active[:1],direct=direct,original=orig,raw=[x]).items():
        f=seq[0] if seq else x;s=seq[1] if len(seq)>1 else f
        out['models'][k]=dict(depth=len(seq),fast=a['evaluate'](data,f,3,2),slow=a['evaluate'](data,s,12,1))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(10400,10420)],default=lambda x:x.tolist(),allow_nan=False))
