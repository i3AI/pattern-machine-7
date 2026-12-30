import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r719.unit import Net,E
def world(k):
    r=np.random.default_rng([719,k])
    a=np.stack([r.permutation(36)%6 for _ in range(3)])
    b=a.copy()
    for j in range(6):b[0,r.choice(np.flatnonzero(a[0]==j),3,False)]=(j+1)%6
    l,h=[r.permutation(36).reshape(6,6) for _ in range(2)]
    def maps(t):return np.stack([w[u[:,None],u] for w,u in zip([l,l,h],t)])
    m=np.zeros((3,36,36),bool)
    for v in m:
        i,j=np.triu_indices(36);s=r.permutation(666)[:222]
        v[i[s],j[s]]=1;v|=v.T.copy()
    a,b=maps(a),maps(b)
    q=np.random.default_rng([719,k,1]);test=[]
    for i in range(2):
        pool=np.argwhere(m[i]);t=[]
        while sum(map(len,t))<4096:
            x=pool[q.integers(len(pool),size=(8192,2))].reshape(-1,4)
            def ok(w):
                z=w[i,x[:,::2],x[:,1::2]]
                return m[2,z[:,0],z[:,1]]
            t.append(x[ok(a)&ok(b)])
        g=q.normal(size=(512,36))
        test.append((np.concatenate(t)[:4096],g/np.linalg.norm(g,axis=1,keepdims=True)))
    return r,a,b,m,test
def batch(r,w,m):
    out=[]
    for f,v in zip(w,m):
        u=np.argwhere(~v)
        x=u[r.integers(len(u),size=432)]
        y=np.where(r.random(432)<.12,r.integers(36,size=432),f[*x.T])
        out.append((x,y))
    return out
from pm7.integrated.r720.unit import update,grid,predict
from copy import deepcopy
def draw(r,b,m,i):
    pool=np.argwhere(~m[i])
    a=pool[r.integers(len(pool),size=24)]
    x=pool[r.integers(len(pool),size=(432,2))]
    def noise(y):return np.where(r.random(y.shape)<.12,r.integers(36,size=y.shape),y)
    z=b[i,x[:,:,0],x[:,:,1]]
    return a,noise(b[i,*a.T]),x,noise(b[2,*z.T]),noise(z)
def evaluate(net,i,x,g,b,old):
    z=b[i,x[:,::2],x[:,1::2]]
    y=b[2,z[:,0],z[:,1]]
    p,q=predict(net,x,z,old);mid=q[:,0]
    err=((p-E[y][:,None])**2).sum(-1)
    pick=(p.reshape(512,8,8,36)*g[:,None,None,:]).sum(-1).argmax(1)
    val=np.take_along_axis(g,y.reshape(512,8),1)
    regret=val.max(1)[:,None]-np.take_along_axis(val,pick,1)
    def sample(j):
        sl=slice(8*j,8*j+8)
        return dict(j=int(j),x=x[sl],g=g[j],p=p[sl],y=y[sl],z=z[sl],mid=mid[sl],pick=pick[j],regret=regret[j],val=val[j])
    metrics=dict(lower=((q-E[z][:,None])**2).sum(-1).mean((0,2)))
    return [sample(0),sample(regret[:,0].argmax())],metrics,np.stack([regret,err.reshape(512,8,8).mean(1)])
def run(k):
    r,a,b,m,test=world(k);net=Net()
    for _ in range(128):net.learn(batch(r,a,m))
    units=[[deepcopy(u) for _ in range(7)] for u in net.units[:2]]
    h=grid(net.units[2]);r=np.random.default_rng([720,k])
    cases=[];metrics=[];s=[]
    for n in [0,4,28]:
        for _ in range(n):
            for i in range(2):
                data=draw(r,b,m,i)
                for j,u in enumerate(units[i]):update(u,h,j,data)
        for i,(x,g) in enumerate(test):
            ex,t,v=evaluate(units[i],i,x,g,b if n else a,h)
            cases.append(ex);metrics.append(t);s.extend(v)
    scores=np.array(s);cost=scores.mean(1)
    return dict(k=k,data=cases,metrics=metrics,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([720,1]).integers(0,12,(50000,12))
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
