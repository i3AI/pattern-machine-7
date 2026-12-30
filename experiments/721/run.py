import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r721.unit import Net,Ridge
def stream(k,d):
    r=np.random.default_rng([721,k,d])
    def rand(*s):return r.normal(size=s)
    u,v=np.split(np.linalg.qr(rand(d,d))[0],2,axis=1)
    H=[u,v*np.sqrt(.75)+u*.5]
    cal=[]
    for h in H:
        z=rand(128*d,d);cal.append((z,z@h+.1*rand(len(z),d//2)))
    w=rand(2*d,d);new=.6*w+.8*rand(2*d,d)
    def obs(n,m):
        x=rand(n,2*d)/np.sqrt(2*d)
        return x,x@m+.1*rand(n,m.shape[1])
    init=obs(8*d,w)
    blocks=[(j,*obs(d,new@H[j]),*obs(1,new)) for j in range(2) for _ in range(32)]
    return H,cal,w,new,init,blocks
def test(k,d):
    r=np.random.default_rng([721,k,d,1])
    x=r.normal(size=(512,2*d))/np.sqrt(2*d)
    q=r.normal(size=(512,d))
    return x,q/np.linalg.norm(q,axis=1,keepdims=True)
def run(k):
    data=[];scores=[]
    for d in [8,24]:
        H,cal,w,new,init,blocks=stream(k,d)
        learned=[]
        for x,y in cal:
            u=Ridge(d,d//2);u.add(x,y);learned.append(u.fit())
        net=Net(learned,*init)
        x,q=test(k,d)
        for stage in range(3):
            if stage:
                for block in blocks[(stage-1)*32:stage*32]:net.update(*block)
            z=x@(new if stage else w)
            p=(x@net.models()).transpose(1,0,2)
            true=(z*q).sum(1);out=(p*q[:,None]).sum(2)
            loss=(out-true[:,None])**2
            scores.extend([loss,((p-z[:,None])**2).mean(2)]+[((p@h-(z@t)[:,None])**2).mean(2) for h,t in zip(learned,H)])
            def ex(i):
                return dict(x=x[i],q=q[i],z=z[i],p=p[i],y=true[i],out=out[i],i=int(i),instruments=[dict(observed=z[i]@t,forecast=p[i]@h) for h,t in zip(learned,H)])
            data.append([ex(0),ex(loss[:,0].argmax())])
    scores=np.stack(scores);cost=scores.mean(1)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([721,1]).integers(0,12,(50000,12))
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
