from pathlib import Path
import numpy as np,sys,json,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.stream_v1 import Stream
from pm7.choice_v1 import actions,choose
base=runpy.run_path(str(here.parent/'311/run.py'))
def run():
    keys=[(s,m) for s in range(31200,31220) for m in range(2)]
    streams=[base['data'](s,m) for s,m in keys]
    maps=np.stack([base['rules'](np.random.default_rng(s)) for s,m in keys])
    goals=np.stack([np.random.default_rng([s,312,m]).normal(size=(200,6)) for s,m in keys])
    goals/=np.linalg.norm(goals,axis=-1,keepdims=True)
    n=len(keys);T=max(len(a[0]) for a in streams)
    X=np.zeros((T,n,6));Y=X.copy();D=np.zeros((T,n),int)
    query=np.full((T,n),-1);later=np.zeros((n,200),int)
    for j,(x,y,d,ev) in enumerate(streams):
        X[:len(x),j]=x;Y[:len(x),j]=y;D[:len(x),j]=d
        starts=np.flatnonzero(np.r_[True,np.diff(ev)!=0])
        ticks=starts[399:599]+9
        assert (ticks<starts[400:]).all()
        query[ticks,j]=np.arange(200)
        later[j]=d[starts[400:]]
    net,mark=Stream(n),Stream(n)
    counts=np.zeros((n,8,8),int);reward=np.full((n,200,7),np.nan)
    examples=[[] for _ in keys]
    for t in range(T):
        prev=net.last.copy()
        change=net.observe(X[t],Y[t])
        mark.observe(X[t],Y[t],D[t])
        ix=np.flatnonzero(change&(prev>=0))
        counts[ix,prev[ix],net.last[ix]]+=1
        j=np.flatnonzero(query[t]>=0)
        if not len(j):continue
        q=query[t,j];g=goals[j,q]
        snapshot=[a[j].copy() for a in (net.w,net.upper.forecast,net.last,mark.w,mark.upper.forecast,counts)]
        pick,pred,prob=choose(net,mark,counts,j,g)
        for v,a in zip(snapshot,(net.w,net.upper.forecast,net.last,mark.w,mark.upper.forecast,counts)):
            assert np.array_equal(v,a[j])
        assert (pick>=0).all() and (pick<12).all() and np.allclose(prob.sum(2),1)
        ids=later[j,q]
        truth=maps[j,ids]
        out=actions@truth
        score=(out*g[:,None]).sum(-1)
        pick=np.column_stack((pick,score.argmax(1)))
        observed=out[np.arange(len(j))[:,None],pick]
        result=(observed*g[:,None]).sum(2)
        assert np.allclose(result[:,-1],np.abs((truth@g[:,:,None])[:,:,0]).max(1))
        reward[j,q]=result
        for h,b in enumerate(j):
            examples[b].append(dict(tick=t+1,goal=g[h],choice=pick[h],prediction=pred[h],truth=observed[h],reward=result[h],prob=prob[h],rule=ids[h]))
    assert np.isfinite(reward).all()
    rows=[]
    for j,(s,m) in enumerate(keys):
        if not m:rows.append(dict(seed=s))
        a=reward[j].mean(0)
        assert a[6]>a[2]
        fraction=(a[0]-a[2])/(a[6]-a[2])
        cases=[0,int((reward[j,:,6]-reward[j,:,0]).argmax()),int((reward[j,:,0]-reward[j,:,2]).argmax())]
        rows[-1][['structured','independent'][m]]=dict(mean=a,fraction=fraction,passes=fraction>=.6 and a[0]>max(a[1],a[4]) and abs(a[0]-a[5])<=.05,beats=a[0]>=a[3]+.05,examples=[examples[j][i] for i in cases])
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
