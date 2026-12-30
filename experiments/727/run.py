import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r727.unit import Unit
def feat(x,u):return (abs(x@u)-np.sqrt(2/np.pi))/np.sqrt(1-2/np.pi)
def world(k):
    r=np.random.default_rng([727,k])
    u=np.linalg.qr(r.normal(size=(12,12)))[0]
    maps=[np.linalg.qr(r.normal(size=(6,4)))[0].T for _ in range(3)]
    w=[np.vstack([r.normal(size=(12,8))/np.sqrt(12),np.zeros(8)]) for _ in range(3)]
    h=[np.vstack([r.normal(size=(8,6))/np.sqrt(8),np.zeros(6)]) for _ in range(3)]
    q=np.random.default_rng([727,k,1]);menus=[]
    for i in range(3):
        x=q.normal(size=(512,8,12));g=q.normal(size=(512,6))
        menus.append((x,g/np.linalg.norm(g,axis=1,keepdims=True)))
    return r,u,maps,w,h,menus
def draw(r):
    x=r.normal(size=(16,16,12));noise=.15*r.normal(size=(16,16,6))
    return x,noise,r.random((16,16)).argsort(1)
def evaluate(model,x,g,u,m):
    y=feat(x,u)@m
    p,w,h=model.issue(x)
    pick=(p*g[:,None,None]).sum(-1).argmax(2)
    val=(y*g[:,None]).sum(-1)
    loss=val.max(1)[:,None]-np.take_along_axis(val,pick,1)
    err=((p-y[:,None])**2).mean((2,3))
    def ex(t):return dict(t=int(t),x=x[t],g=g[t],p=p[t],y=y[t],pick=pick[t],loss=loss[t],weights=w,hidden=h)
    return [ex(0),ex(loss[:,0].argmax())],[loss,err]
def run(k):
    data=[];s=[]
    for mode in range(2):
        r,b,maps,w,h,menus=world(k)
        u=[b[:,:4],b[:,4:8],b[:,4+mode*4:8+mode*4]]
        models=[]
        for i,count in enumerate([256,256,64]):
            a=Unit(w[i],h[i],models);models.append(a)
            for t in range(count):
                x,noise,perm=draw(r);y=feat(x,u[i])@maps[i]+noise
                a.learn(x,y[np.arange(16)[:,None],perm])
                if t==count-1 or (i==2 and t==3):
                    ex,loss=evaluate(a,*menus[i],u[i],maps[i])
                    data.append(ex);s.extend(loss)
        for i in [0,1]:
            ex,loss=evaluate(models[i],*menus[i],u[i],maps[i])
            data.append(ex);s.extend(loss)
    s=np.stack(s);cost=s.mean(1)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),s
def stats(a):
    idx=np.random.default_rng([727,1]).integers(0,12,(50000,12))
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
