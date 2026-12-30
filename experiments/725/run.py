import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r725.unit import Agent
def world(k,N):
    r=np.random.default_rng([725,k,N])
    a=r.normal(size=12);a/=np.linalg.norm(a)
    w=np.column_stack([a,np.linalg.qr(r.normal(size=(12,6)))[0]])
    x=r.normal(size=(4608,8,12));g=r.normal(size=(4608,7))
    g[:512,1:]=0;g[::4,1:]=0;g/=np.linalg.norm(g,axis=1,keepdims=True)
    return x,g,x@w,.15*r.normal(size=(4608,7)),r.integers(8,size=4608),[r.permutation(N) for _ in range(4096//N)]
def run(k):
    scores=[];cost=[];data=[];acc=[]
    for N in [16,64]:
        x,g,y,noise,explore,perms=world(k,N)
        agents=[Agent(j) for j in range(6)];a=np.arange(N)
        loss=np.zeros((4608,6));correct=np.full_like(loss,-1.);actions=np.zeros_like(loss)
        cases=[];worst=-1
        for t in range(0,4608,N):
            ix=t+a
            p=np.stack([u.issue(x[ix]) for u in agents],1)
            v=(y[ix]*g[ix,None]).sum(2)
            greedy=(p*g[ix,None,None]).sum(3).argmax(2)
            loss[ix]=v.max(1)[:,None]-v[a[:,None],greedy]
            pick=np.tile(explore[ix,None],(1,6)) if t<1536 else greedy
            actions[ix]=pick
            ids=[]
            for j,u in enumerate(agents):
                b=pick[:,j];z=y[ix,b]+noise[ix]
                if t<512:u.learn(x[ix,b],z[:,0]);continue
                perm=perms[(t-512)//N];inv=np.argsort(perm)
                h=u.learn(x[ix,b],z[:,0],z[perm,1:],inv if j==4 else None)
                if h is not None:correct[ix,j]=h==inv
                ids.append(h)
            if t>=1536:
                def ex(i):
                    return dict(t=int(t+i),x=x[t+i],g=g[t+i],p=p[i],y=y[t+i],pick=pick[i],loss=loss[t+i],true=int(inv[i]),matched=[int(h[i]) if h is not None else -1 for h in ids])
                if t in [1536,2560]:cases.append(ex(1))
                if t>=2560:
                    j=np.where(ix%4,loss[ix,0],-1).argmax()
                    if loss[t+j,0]>worst:bad=ex(j);worst=loss[t+j,0]
        data.append(cases+[bad]);scores.append(np.stack([loss,correct,actions]))
        acc.append(correct[2560:].mean(0))
        times=np.arange(4608)
        cost.extend([loss[256:512].mean(0),loss[(times>=1536)&(times<2560)&(times%4!=0)].mean(0),loss[2560::4].mean(0),loss[(times>=2560)&(times%4!=0)].mean(0)])
    cost=np.array(cost)
    return dict(k=k,data=data,acc=acc,cost=cost,win=cost[:,0]<cost[:,1]),np.stack(scores)
def stats(a):
    idx=np.random.default_rng([725,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
