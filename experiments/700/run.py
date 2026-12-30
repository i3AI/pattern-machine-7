from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r700.unit import Net
import copy
def world(k):
    r=np.random.default_rng([700,k])
    ids=r.permutation(32).reshape(4,8);group=np.argsort(ids.ravel())//8
    mate=np.empty(32,int);mate[ids]=ids[:,np.arange(8)^1]
    sign=r.choice([-1,1],32)
    # Randomly choose invariant instruments independently of partner positions.
    role=sign.copy()
    for row in ids:role[r.choice(row,2,replace=False)]=0
    bias=sign-role
    perm=np.random.default_rng([700,k,2]).permutation(32)
    def draw(n,test):
        D=r.choice([-1,1],(n,4));D[:,3]=D[:,:3].prod(1)*(-1 if test else 1)
        seq=np.argsort(r.random((n,32)),axis=1)
        if test:
            j=mate[seq[:,0]];m=np.where(seq==j[:,None])[1]
            seq[np.arange(n),m]=seq[:,1];seq[:,1]=j
        z=seq[:,:9 if test else 8]
        x=r.choice([-1,1],(n,32,4))
        now=r.choice([-1,1],(n,32))
        signal=bias[z]+role[z]*D[np.arange(n)[:,None],group[z]]
        y=x[np.arange(n)[:,None],perm[z]]*signal[:,:,None]*np.where(r.random((*z.shape,4))<.85,1,-1)
        target=now[np.arange(n),perm[z[:,0]]]*signal[:,0]*np.where(r.random(n)<.85,1,-1)
        return z,x,y,now,target,D
    G=np.random.default_rng([700,k,3]).normal(size=(32,16));G/=np.linalg.norm(G,axis=1,keepdims=True)
    return perm,mate,role,draw(8192,False),draw(2048,True),G
def run(k):
    perm,mate,role,(Z,X,Y,_,_,_),(z,x,y,now,target,_),G=world(k)
    net=Net(k,mate,perm);log=[]
    for j in range(0,len(Z),16):
        net.learn(Z[j:j+16],X[j:j+16],Y[j:j+16])
        log.append((net.choice==perm).mean(1))
    cost=[];cases=[];scores=[];change=role[z[:,0]]!=0
    for n in [8,1]:
        p,details=net.predict(z[:,:n+1],x,y[:,:n+1],now)
        loss=(p-target)**2/4
        truth=target.reshape(-1,16)@G.T;act=np.where(p.reshape(8,-1,16)@G.T>=0,1,-1)
        regret=abs(truth)-act*truth
        cost.extend([loss.mean(1),regret.mean((1,2)),loss[:,change].mean(1),loss[:,~change].mean(1)])
        scores.append(np.stack([loss.reshape(8,128,16).mean(2),regret.mean(2)]))
        def sample(t):
            b=t//16;s=slice(b*16,b*16+16)
            return dict(t=int(t),z=z[t,:n+1],x=x[t],y=y[t,1:n+1],now=now[t],answer=int(target[t]),details=[[v[t] for v in row] for row in details],p=(p[:,t]+1)/2,goal=G[0],allp=p[:,s],truth=target[s],act=act[:,s.start//16,0],loss=regret[:,s.start//16,0])
        cases.append([sample(i) for i in (np.flatnonzero(change)[0],np.flatnonzero(~change)[0],loss[0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1],perm=perm,choice=net.choice,role=role,log=log,N=net.N),np.stack(scores)
def stats(rows):
    idx=np.random.default_rng([700,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

