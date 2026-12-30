from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r641.correct import Correct,solve,sufficient
def source(k):
    rng=np.random.default_rng([641,k]);n=256;g=4
    group=rng.permutation(n)%g;refs=rng.choice(n,32,replace=False)
    rank=rng.random((32,n));rank[np.arange(32),refs]=-1;rank=rank.argsort(1).argsort(1)
    F=np.linalg.qr(rng.normal(size=(g,4,4)))[0]*rng.choice([-1,1],(g,1,4))
    reset=rng.random((2568,g))<.04;reset[0]=True
    W=rng.normal(size=(2568,g,4));W/=np.linalg.norm(W,axis=2,keepdims=True)
    for i in range(1,len(W)):
        w=(W[i-1,:,None,:]@F)[:,0]
        W[i,~reset[i]]=w[~reset[i]]
    X=rng.normal(size=(2568,n,4));X[1536:2048]=rng.choice([-1.,1.],(512,n,4))
    Y=(X*W[:,group]).sum(2)+.1*rng.normal(size=(2568,n))
    return group,refs,rank,F,reset,W,X,Y
def aggregate(cost):
    ans=[]
    for h in range(3):
        for t in (1024,1536,2048):ans.append(cost[t:t+512,h,:8].mean(0))
        v=cost[1536:2560,h]
        for q in (8,17):ans.append(v[:,q:q+8].sum(0)/v[:,q+8].sum())
    return np.stack(ans)
def run(k):
    group,refs,rank,F,reset,W,X,Y=source(k)
    u=Correct(256,refs);cost=[];cases={};diag=[]
    rng=np.random.default_rng([641,k,1])
    for t in range(2560):
        I=rng.choice(256,8,replace=False);x=X[t];y=Y[t]
        states,w,mask,index,ok=u.issue(x,I,y[I])
        S=mask.astype(float)@sufficient(x,y)
        states=np.concatenate([states,solve(S)[None]])
        forecast=u.forecast(states)
        q=X[[t,t+1,t+8]];target=Y[[t,t+1,t+8]]
        pred=(forecast[:,:,index]*q[:,None]).sum(3)*ok
        loss=np.square(pred-target[:,None])
        valid=np.ones((3,256),bool);valid[0,I]=False
        changed=reset[t,group];stay=valid&~changed;new=valid&changed
        cost.append(np.column_stack([(loss*valid[:,None]).sum(2)/valid.sum(1,keepdims=True),
          (loss*stay[:,None]).sum(2),stay.sum(1),(loss*new[:,None]).sum(2),new.sum(1)]))
        if t>=1024:
            g=t//512-2;diff=cost[-1][0,0]-cost[-1][0,4]
            diag.append([(w[0,index]*stay[0]).sum(),stay[0].sum(),(w[0,index]*new[0]).sum(),new[0].sum()])
            if g not in cases or diff>cases[g][0]:
                j=int(np.argmax(np.where(valid[0],loss[0,0]-loss[0,4],-np.inf)))
                item=dict(t=t,j=j,I=I,q=q,target=target,pred=pred,states=states,upper=forecast[:,0],index=index,ok=ok,links=mask[index[j]],changed=changed,w=w,p=u.p,odds=u.odds.copy())
                cases[g]=(diff,item if g not in cases else cases[g][1],item)
        u.update(x,y,S,states,forecast)
    cost=np.stack(cost);avg=aggregate(cost);d=np.array(diag).reshape(3,512,4).sum(1)
    return dict(k=k,group=group,refs=refs,cost=avg,diag=d[:,::2]/d[:,1::2],win=avg[:,0]<avg[:,1],samples=[s for g in range(3) for s in cases[g][1:]]),cost
def stats(rows):
    idx=np.random.default_rng([641,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

