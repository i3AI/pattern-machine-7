from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r681.unit import Net
sys.path.insert(0,str(here))
import source
def world(k):
    r=np.random.default_rng([681,k])
    images=source.load()[0][k].astype(float);images-=images[:2304].mean(0)
    x=images@np.linalg.eigh(images[:2304].T@images[:2304])[1][:,-8:]
    x/=x[:2304].std(0)
    split=256+136*384
    ids=np.vstack([r.integers(2304,size=(split,8)),r.integers(2304,3072,size=(256+136*64,8))])
    x=x[ids];n=len(x)
    w=r.normal(size=(8,8));w/=np.linalg.norm(w,axis=1,keepdims=True)
    s=(x*w).sum(2);slow=r.permutation(8)<4
    A=r.choice([-1,1],(n,8));obs=.3*r.normal(size=A.shape)
    cs=np.cumsum(np.vstack([np.zeros((21,8)),s]),0)
    state=np.where(slow^(np.arange(n)[:,None]>=256+136*192),(cs[12:12+n]-cs[:n])/np.sqrt(12),(cs[21:]-cs[17:17+n])/2)
    right=np.roll(state,-1,1)
    obs[2:]+=A[:-2]*state[:-2];obs[8:]+=A[:-8]*right[:-8]
    return x,slow,A,obs,np.stack([state,right],2),w,ids
def run(k):
    x,slow,A,obs,T,w,ids=world(k);net=Net(k);net.issue(x[:256])
    r=np.random.default_rng([681,k,2]);rand=np.random.default_rng([681,k,4])
    G=np.random.default_rng([681,k,3]).normal(size=(64,16));G/=np.linalg.norm(G,axis=1,keepdims=True)
    cases=[];matches=[];H=[];worst=-1;base=[]
    for t in range(448):
        start=256+136*t
        if t==384:net.issue(x[start:start+256])
        if t>=384:start+=256
        idx=start+np.arange(128)
        target=A[idx,:,None]*np.stack([obs[idx+2],obs[idx+8]],2);truth=T[idx]
        V=net.issue(x[start:start+136]);terms=V[-1][:128]
        direct=net.adv>=0;coin=rand.random((8,2))<.5
        delay=np.stack([slow,np.roll(slow,-1)],1)^(t>=192)
        matches.append([direct[~delay].mean(),1-direct[delay].mean()])
        def pick(mask):return np.where(mask[:,:,None],terms[:,:,:2],terms[:,:,2:]).sum(2)
        p=np.concatenate([pick(direct)[:,None],pick(coin)[:,None],V[-2][:128]],1)
        score=truth.reshape(128,16)@G.T;act=np.where(p.reshape(128,6,16)@G.T>=0,1,-1)
        loss=abs(score[:,None])-act*score[:,None]
        H.append(np.stack([loss.mean((0,2)),((p-truth[:,None])**2).mean((0,2,3))]))
        if t<384:net.learn(V,target,r.choice([-1,1],(128,8,2)))
        else:
            base.append(abs(score).mean())
            j,g=np.unravel_index(loss[:,0].argmax(),(128,64))
            if t==384 or loss[j,0,g]>worst:
                def sample(i,b):
                    return dict(t=t,j=int(i),g=int(b),goal=G[b].reshape(8,2),x=x[idx[i]],msg=V[-3][i],W=net.W,direct=direct,coin=coin,p=p[i],truth=truth[i],target=target[i],act=act[i,:,b],loss=loss[i,:,b])
                if t==384:cases.append(sample(0,0))
                elif len(cases)>1:cases.pop()
                cases.append(sample(j,g));worst=loss[j,0,g]
    H=np.stack(H);cost=np.vstack([H[384:].mean(0),H[160:192].mean(0),H[352:384].mean(0)])
    return dict(k=k,data=dict(cases=cases,baseline=np.mean(base),matches=matches),cost=cost,win=cost[:,0]<cost[:,1]),H
def stats(rows):
    idx=np.random.default_rng([681,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

