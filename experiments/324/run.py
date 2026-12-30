from pathlib import Path
import sys,json
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
from pm7.routes_v1 import Routes,posterior

def test(rng,truth,net,models,l,filtered):
    n=512
    batch=[]
    while sum(len(x) for x in batch)<n:
        s=rng.integers(12,size=(n,l))
        path=[rng.integers(6,size=n)]
        missing=np.zeros(n,bool)
        for a in s.T:
            missing|=net.rows[a,path[-1]]<0
            path.append(truth[a,path[-1]])
        rows=np.column_stack([s,*path])
        batch.append(rows[missing] if filtered else rows)
    data=np.concatenate(batch)[:n]
    s,path=data[:,:l],data[:,l:]
    def mask(ix=None):
        z=rng.random((n,6))
        if ix is not None:z[np.arange(n),ix]=-1
        return z.argsort(1).argsort(1)<3
    left,right=mask(path[:,0]),mask(path[:,-1])
    maps=[*models,models[0],models[0],np.eye(6)[truth]]
    belief=np.stack([posterior(m,s,left,right,forward=i==4,hard=i==5) for i,m in enumerate(maps)],1)
    assert np.allclose(belief.sum(2),1)
    if l==2:
        for i,m in enumerate(maps):
            for j in range(4):
                a,b=s[j]
                v=np.zeros(6)
                for u,h,t in np.ndindex(6,6,6):
                    if (left[j,u] if i!=5 else u==left[j].argmax()) and (i==4 or right[j,t]):
                        v[h]+=m[a,u,h]*m[b,h,t]
                assert np.allclose(belief[j,i],v/v.sum() if v.sum() else 1/6)
    ask=mask()
    p=(belief*ask[:,None]).sum(2)
    y=ask[np.arange(n),path[:,l//2]]
    loss=(p-y[:,None])**2
    def example(i):
        return dict(signs=s[i].tolist(),path=path[i].tolist(),left=np.where(left[i])[0].tolist(),right=np.where(right[i])[0].tolist(),ask=np.where(ask[i])[0].tolist(),answer=int(y[i]),belief=belief[i].tolist(),p=p[i].tolist())
    return dict(error=loss.mean(0).tolist(),accuracy=((p>=.5)==y[:,None]).mean(0).tolist(),examples=[example(i) for i in [0,loss[:,0].argmax(),(loss[:,2]-loss[:,0]).argmax()]])
def run(seed):
    rng=np.random.default_rng(seed)
    labels=rng.permutation(12)//4
    truth=np.array([rng.permutation(6) for _ in range(3)])[labels]
    order=np.array([rng.permutation(6) for _ in range(12)])
    r=dict(seed=seed,truth=truth.tolist())
    for k in (3,5):
        net=Routes(12,6)
        for j in rng.permutation(12*k):
            a=j//k
            u=order[a,j%k]
            net.learn(a,u,truth[a,u])
        models,g=net.models()
        assert np.allclose(models.sum(-1),1)
        same=(g[:,None]==g[None])
        bad=(truth[:,None]!=truth[None]).any(-1)
        missing=net.rows<0
        d=dict(rows=net.rows.tolist(),groups=g.tolist(),count=len(set(g)),false=int((same&bad).sum()//2),
            recovery=(models[:,missing,:]*np.eye(6)[truth[missing]]).sum(-1).mean(1).tolist())
        for l in (2,8):
            for filt in (True,False):
                d[str(l) if filt else 'all'+str(l)]=test(rng,truth,net,models,l,filt)
        x=np.array([d[str(l)]['error'] for l in (2,8)])
        d['passes']=bool((x[:,0,None]<=.9*x[:,2:6]).all() and (x[:,0]<=x[:,6]+.04).all())
        d['peer']=bool((x[:,0]<=.95*x[:,1]).all())
        r[str(k)]=d
    return r
if __name__=='__main__':
    (root/'results.json').write_text(json.dumps([run(i) for i in range(32400,32420)]))
