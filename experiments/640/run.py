from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r640.dynamics import Dynamics
def source(k):
    rng=np.random.default_rng([640,k]);n=256;g=4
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
    for h in range(2):
        for t in (1024,1536,2048):ans.append(cost[t:t+512,h,:8].mean(0))
        v=cost[1536:2552,h]
        for q in (8,17):ans.append(v[:,q:q+8].sum(0)/v[:,q+8].sum())
    return np.stack(ans)
def run(k):
    group,refs,rank,F,reset,W,X,Y=source(k)
    u=Dynamics(256,refs,rank,group);cost=[];cases={};diag=[]
    P=np.stack([.96**h*np.linalg.matrix_power(F,h) for h in [1,8]])
    for t in range(2560):
        q=X[[t+1,t+8]]
        out,z,upper,index,ok,mask=u.issue(X[t],Y[t],q)
        state=(W[t,:,None,:]@P)[:,:,0]
        law=(q*state[:,group]).sum(2)
        pred=np.concatenate([out,law[:,None]],1);target=Y[[t+1,t+8]]
        loss=np.square(pred-target[:,None])
        changed=np.stack([reset[t+1:t+h+1].any(0)[group] for h in (1,8)])
        cost.append(np.column_stack([loss.mean(2),(loss*~changed[:,None]).sum(2),(~changed).sum(1),(loss*changed[:,None]).sum(2),changed.sum(1)]))
        diag.append([ok.mean(),(group[refs[index[ok]]]==group[ok]).mean()])
        if t>=1024:
            g=t//512-2;diff=loss[1,0].mean()-loss[1,5].mean()
            if g not in cases or diff>cases[g][0]:
                j=int(np.argmax(loss[1,0]-loss[1,5]))
                item=dict(t=t,j=j,x=X[t],y=Y[t],q=q,target=target,pred=pred,z=z,upper=upper,index=index,ok=ok,links=mask[index[j]],changed=changed)
                cases[g]=(diff,item if g not in cases else cases[g][1],item)
    cost=np.stack(cost);avg=aggregate(cost)
    return dict(k=k,group=group,refs=refs,cost=avg,diag=np.array(diag[1024:]).reshape(3,512,2).mean(1),win=avg[:,0]<avg[:,5],samples=[s for g in range(3) for s in cases[g][1:]]),cost
def stats(rows):
    idx=np.random.default_rng([640,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

