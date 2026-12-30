from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r698.unit import Net
import copy
def world(k):
    r=np.random.default_rng([698,k])
    ids=r.permutation(32).reshape(4,8);group=np.argsort(ids.ravel())//8
    mate=np.empty(32,int);mate[ids]=ids[:,np.arange(8)^1]
    order=np.stack([r.permutation(4) for _ in range(32)]).ravel()
    role=np.array([0,0,1,-1])[order];bias=np.array([1,-1,0,0])[order]
    moved=np.zeros(32,bool);moved[ids[:,:4]]=True
    groups=np.stack([group,(group+moved)%4])
    stage=np.repeat(np.arange(4),[1024,1024,512,512])
    def draw(test):
        n=len(stage)*16
        D=r.choice([-1,1],(n,4));D[:,3]=D[:,:3].prod(1)*(-1 if test else 1)
        seq=np.argsort(r.random((n,32)),axis=1)
        if test:
            j=mate[seq[:,0]];m=np.where(seq==j[:,None])[1]
            seq[np.arange(n),m]=seq[:,1];seq[:,1]=j
        seq=seq[:,:9 if test else 8]
        z=4*seq+r.integers(4,size=seq.shape)
        grp=groups[np.repeat(stage%2,16)[:,None],seq]
        y=(bias[z]+role[z]*D[np.arange(n)[:,None],grp])*np.where(r.random(z.shape)<.9,1,-1)
        return z.reshape(-1,16,z.shape[1]),y.reshape(-1,16,z.shape[1])
    G=np.random.default_rng([698,k,3]).normal(size=(32,16));G/=np.linalg.norm(G,axis=1,keepdims=True)
    return groups,mate,moved,role,draw(False),draw(True),G,stage
windows=[(768,1024),(1024,1056),(1792,2048),*[(a+i,a+j) for a in [2048,2560] for i,j in [(0,32),(32,128),(256,512)]]]
def summarize(H,mask):
    cost=[]
    for sl in [np.arange(i,j) for i,j in windows]+[np.r_[2080:2176,2592:2688]]:
        E=H[sl,:,:16].transpose(0,2,1)
        cost.extend([E.mean((0,1)),E[mask[sl]].mean(0),E[~mask[sl]].mean(0),H[sl,:,16:].mean((0,2))])
    return np.stack(cost)
def run(k):
    groups,mate,moved,role,(Z,Y),(X,T),G,stage=world(k);net=Net(k,mate)
    scores=[];cases=[];log=[];worst=-1
    for t,s in enumerate(stage):
        z,y=X[t],T[t];p,w,pool,ch,joint=net.issue(z,y,groups[s%2],role)
        log.append(np.r_[ch,joint])
        truth=G@y[:,0];act=np.where(p@G.T>=0,1,-1);regret=abs(truth)-act*truth
        scores.append(np.hstack([((p-y[:,0])/2)**2,regret]))
        def sample(i,g):
            return dict(t=t,i=int(i),g=int(g),z=z[i],y=y[i],mu=net.mean[z[i]],w=w[:,i],pool=pool[:,i],p=p[:,i],allp=p,truth=y[:,0],goal=G[g],act=act[:,g],loss=regret[:,g])
        if t in (960,1024,1900,2048,2112,2560,2624):cases.append(sample(0,0))
        if t>=2048 and regret[0].max()>worst:worst=regret[0].max();bad=sample(0,regret[0].argmax())
        net.learn(Z[t],Y[t],t)
    H=np.stack(scores);cost=summarize(H,moved[X[:,:,0]//4])
    return dict(k=k,data=cases+[bad],cost=cost,win=cost[:,0]<cost[:,1],log=log,moved=moved),H
def stats(rows):
    idx=np.random.default_rng([698,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

