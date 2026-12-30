from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r638.field import Field,fit
def source(k):
    rng=np.random.default_rng([638,k])
    for t in range(2048):
        if t in (0,1024):group=rng.permutation(128)%4
        W=rng.normal(size=(4,4));W/=np.linalg.norm(W,axis=1,keepdims=True)
        x=rng.normal(size=(128,4)) if t%1024<768 else rng.choice([-1.,1.],(128,4))
        y=(x*W[group]).sum(1)+.1*rng.normal(size=128)
        idx=rng.permutation(128)
        yield group,x,y,idx[:32],idx[32:]
def groups():
    return [np.arange(i,i+(64 if i==1024 else 256)) for i in (512,768,1024,1536,1792)]
def run(k):
    u=Field(128);cost=[];cases={};a,b=np.triu_indices(128,1)
    bins=groups();which=np.full(2048,-1)
    for i,ix in enumerate(bins):which[ix]=i
    for t,(group,x,y,I,H) in enumerate(source(k)):
        pred=u.issue(x,I,y[I],H)
        true=group[H,None]==group[I]
        pred=np.vstack([pred,fit(true.astype(float),x[I],y[I],x[H])])
        loss=np.square(pred-y[H]).mean(1)
        links=u.S[a,b]>.5;target=group[a]==group[b];good=(links&target).sum()
        cost.append(np.r_[loss,good/max(1,links.sum()),good/target.sum()])
        g=which[t]
        if g>=0:
            diff=loss[0]-loss[3]
            if g not in cases or diff>cases[g][0]:
                j=int(np.argmax(np.square(pred[0]-y[H])-np.square(pred[3]-y[H])))
                item=dict(t=t,x=x,y=y,I=I,H=H,group=group,pred=pred,j=j,score=u.S[H[j]].copy())
                cases[g]=(diff,item if g not in cases else cases[g][1],item)
        u.update(x,y)
    cost=np.stack(cost);avg=np.stack([cost[ix].mean(0) for ix in bins])
    return dict(k=k,cost=avg[:,:8],links=avg[:,8:],win=avg[:,0]<avg[:,3],samples=[s for g in range(5) for s in cases[g][1:]]),cost
def stats(rows):
    idx=np.random.default_rng([638,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

