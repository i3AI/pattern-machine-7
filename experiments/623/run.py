from pathlib import Path
import sys,numpy as np,json,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r623.feedback import Feedback
src=importlib.import_module('experiments.622.run')
def run(arg):
    k,s=arg
    z,p,m,g=src.data(k,s);ids=src.groups(g,s)
    rng=np.random.default_rng([623,k,int(s)])
    models=[Feedback(z[0],i) for i in range(3)]
    scores=np.zeros((len(m),3,7));cases=[{} for _ in models]
    lookup=np.full(len(m),-1)
    for j,group in enumerate(ids):lookup[group]=j
    for t,x in enumerate(z[:-1]):
        y=z[t+1];v=m[t,:4];h=m[t,4:];j=lookup[t];quota=None
        for l,u in enumerate(models):
            (pred,o,b,w),a=u.learn(t,x,y,p,m[t],rng,quota)
            if l==0:quota=a[:,2].sum()
            err=((pred[[0,3]][:,h]-y[h])**2).mean(2)
            best=((o[h]-y[h,None])**2).mean(2).min(1)
            scores[t,l]=err[0].mean(),err[1].mean(),best.mean(),*a[:,:4].mean(0)
            if j<0:continue
            case=cases[l];delta=scores[t,l,0]-scores[t,l,1]
            if j not in case or delta>case[j][0]:
                i=h[(err[0]-err[1]).argmax()]
                ex=dict(t=t,j=i,prev=x,v=v,seen=y[v],target=y[i],pred=pred[:,i],opts=o[i],prob=b[i],weights=w[i],route=a[i])
                case[j]=(delta,ex if j not in case else case[j][1],ex)
    samples=[[a for i in range(len(ids)) for a in case[i][1:]] for case in cases]
    cost=np.stack([scores[group].mean(0) for group in ids],1)
    return dict(k=k,insert=s,cost=cost,samples=samples,win=cost[:,:,0]<cost[:,:,1],counts=scores[:,:,4:6].sum(0)*8),scores
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        out=[]
        for r in pool.map(run,[(k,s) for k in range(12) for s in [False,True]]):
            print(r[0]['k'],r[0]['insert'],flush=True);out.append(r)
    rows,scores=zip(*out)
    np.save(here/'scores.npy',np.concatenate(scores))
    (here/'results.json').write_text(json.dumps(rows,default=lambda v:v.tolist(),allow_nan=False))
