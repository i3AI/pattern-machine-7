from pathlib import Path
import sys,numpy as np,json,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r622.contexts import Context
from pm7.integrated.r621.state import Unit
data=importlib.import_module('experiments.620.run').data
def groups(g,s):
    return g+([np.arange(2688,6783),np.arange(6783,10879)] if s else [])
def one(arg):
    k,s,mode=arg
    z,p,m,g=data(k,s)
    u=Context(z[0],mode) if mode<3 else Unit(z[0])
    scores=np.zeros((len(m),4));case={}
    ids=groups(g,s);lookup=np.full(len(m),-1)
    for j,h in enumerate(ids):lookup[h]=j
    for t,x in enumerate(z[:-1]):
        y=z[t+1];v=m[t,:4];h=m[t,4:]
        if mode<3:(pred,o,b,w),a=u.issue(t,x,y,p,m[t])
        else:pred,o,b,w=u.step(t,x,y,p,m[t]);a=np.zeros((8,6),int)
        err=((pred[[0,3]][:,h]-y[h])**2).mean(2)
        best=((o[h]-y[h,None])**2).mean(2).min(1)
        scores[t]=err[0].mean(),err[1].mean(),best.mean(),a.mean()
        j=lookup[t]
        if j<0:continue
        delta=scores[t,0]-scores[t,1]
        if j not in case or delta>case[j][0]:
            i=h[(err[0]-err[1]).argmax()]
            ex=dict(t=t,j=i,prev=x,v=v,seen=y[v],target=y[i],pred=pred[:,i],opts=o[i],prob=b[i],weights=w[i],route=a[i])
            case[j]=(delta,ex if j not in case else case[j][1],ex)
    return np.stack([scores[g].mean(0) for g in ids]),[a for i in range(len(ids)) for a in case[i][1:]],scores
if __name__=='__main__':
    rows=[];scores=[]
    with ProcessPoolExecutor(4) as pool:
        for k in range(12):
            for s in [False,True]:
                cost,samples,loss=zip(*pool.map(one,[(k,s,i) for i in range(4)]))
                cost=np.array(cost)
                rows.append(dict(k=k,insert=s,cost=cost,samples=samples,win=cost[:,:,0]<cost[:,:,1]))
                scores.append(np.stack(loss,1))
                print(k,s,flush=True)
    np.save(here/'scores.npy',np.concatenate(scores))
    (here/'results.json').write_text(json.dumps(rows,default=lambda v:v.tolist(),allow_nan=False))
