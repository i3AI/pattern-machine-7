from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r697.unit import Net,predict
import copy
def world(k):
    r=np.random.default_rng([697,k])
    ids=r.permutation(32).reshape(4,8);group=np.argsort(ids.ravel())//8
    mate=np.empty(32,int);mate[ids]=ids[:,np.arange(8)^1]
    order=np.stack([r.permutation(4) for _ in range(32)]).ravel()
    role=np.array([0,0,1,-1])[order];bias=np.array([1,-1,0,0])[order]
    def draw(n,test):
        D=r.choice([-1,1],(n,4));D[:,3]=D[:,:3].prod(1)*(-1 if test else 1)
        seq=np.argsort(r.random((n,32)),axis=1)
        if test:
            i=seq[:,0];j=mate[i];m=np.where(seq==j[:,None])[1]
            seq[np.arange(n),m]=seq[:,1];seq[:,1]=j
        seq=seq[:,:9 if test else 8]
        z=4*seq+r.integers(4,size=seq.shape)
        y=(bias[z]+role[z]*D[np.arange(n)[:,None],group[seq]])*np.where(r.random(z.shape)<.9,1,-1)
        return z,y,D
    G=np.random.default_rng([697,k,3]).normal(size=(32,16));G/=np.linalg.norm(G,axis=1,keepdims=True)
    return group,mate,role,bias,draw(16384,False),draw(2048,True),G
def run(k):
    group,mate,role,bias,(Z,Y,_),(z,y,_),G=world(k)
    net=Net(k)
    for x,h in zip(Z.reshape(-1,128),Y.reshape(-1,128)):
        net.learn(x,h,mate[x[::2]//4]!=x[1::2]//4)
    L=net.links(group,role);cost=[];cases=[];scores=[]
    change=role[z[:,0]]!=0
    for n in [8,1]:
        p,w,e=predict(net.mean,L,z[:,:n+1],y[:,:n+1])
        loss=((p-y[:,0])**2)/4
        truth=y[:,0].reshape(-1,16)@G.T;act=np.where(p.reshape(9,-1,16)@G.T>=0,1,-1)
        regret=abs(truth)-act*truth
        cost.extend([loss.mean(1),regret.mean((1,2)),loss[:,change].mean(1),loss[:,~change].mean(1)])
        scores.append(np.stack([loss.reshape(9,128,16).mean(2),regret.mean(2)]))
        def sample(t):
            b=t//16;s=slice(b*16,b*16+16)
            return dict(t=int(t),z=z[t,:n+1],y=y[t,:n+1],mu=net.mean[z[t,:n+1]],w=w[:,t],e=e[:,t],p=(p[:,t]+1)/2,goal=G[0],allp=p[:,s],truth=y[s,0],act=act[:,b,0],loss=regret[:,b,0])
        cases.append([sample(i) for i in (np.flatnonzero(change)[0],np.flatnonzero(~change)[0],loss[0].argmax())])
    cost=np.stack(cost)
    mask=(role[:,None]*role!=0)&(np.arange(128)[:,None]//4!=np.arange(128)//4)
    same=group[np.arange(128)//4,None]==group[np.arange(128)//4]
    strength=np.stack([abs(L[:,mask&v]).mean(1) for v in [same,~same]])
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1],strength=strength,mu=net.mean,V=net.V,N=net.N),np.stack(scores)
def stats(rows):
    idx=np.random.default_rng([697,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

