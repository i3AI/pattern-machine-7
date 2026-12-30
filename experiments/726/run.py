import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r726.unit import Model
def feat(x,u):return (abs(x@u)-np.sqrt(2/np.pi))/np.sqrt(1-2/np.pi)
def world(k):
    r=np.random.default_rng([726,k])
    u=np.linalg.qr(r.normal(size=(12,12)))[0]
    maps=[np.linalg.qr(r.normal(size=(6,4)))[0].T for _ in range(2)]
    w=np.vstack([r.normal(size=(12,8))/np.sqrt(12),np.zeros(8)])
    h=[np.vstack([r.normal(size=(8,6))/np.sqrt(8),np.zeros(6)]) for _ in range(2)]
    q=np.random.default_rng([726,k,1]);menus=[]
    for i in range(2):
        x=q.normal(size=(512,8,12));g=q.normal(size=(512,6))
        menus.append((x,g/np.linalg.norm(g,axis=1,keepdims=True)))
    return r,u,maps,w,h,menus
def draw(r):
    x=r.normal(size=(16,16,12));noise=.15*r.normal(size=(16,16,6))
    return x,noise,r.random((16,16)).argsort(1)
def evaluate(models,i,x,g,u,m):
    z=feat(x,u);y=z@m
    pred,codes=zip(*(a.issue(i,z if j==6 else x) for j,a in enumerate(models)))
    p=np.stack(pred,1)
    pick=(p*g[:,None,None]).sum(-1).argmax(2)
    val=(y*g[:,None]).sum(-1)
    loss=val.max(1)[:,None]-np.take_along_axis(val,pick,1)
    err=((p-y[:,None])**2).mean((2,3))
    def ex(t):return dict(t=int(t),x=x[t],g=g[t],p=p[t],y=y[t],pick=pick[t],loss=loss[t],code=[a[t] for a in codes])
    return [ex(0),ex(loss[:,0].argmax())],[loss,err]
def run(k):
    data=[];s=[]
    for mode in range(2):
        r,b,maps,w,h,menus=world(k)
        u=[b[:,:4],b[:,mode*4:mode*4+4]]
        models=[Model(j,w,h) for j in range(8)]
        for t in range(288):
            i=int(t>=256)
            x,noise,perm=draw(r);z=feat(x,u[i]);y=z@maps[i]+noise
            shuffled=y[np.arange(16)[:,None],perm]
            for j,a in enumerate(models):a.learn(i,z if j==6 else x,y if j==5 else shuffled)
            if t in [255,259,287]:
                for l in ([1,0] if t==287 else [i]):
                    ex,loss=evaluate(models,l,*menus[l],u[l],maps[l])
                    data.append(ex);s.extend(loss)
    s=np.stack(s);cost=s.mean(1)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),s
def stats(a):
    idx=np.random.default_rng([726,1]).integers(0,12,(50000,12))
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
