from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.growth_v1 import Space,fit,bias

def run(seed):
    g=np.random.default_rng(seed)
    rank=int(g.integers(3,9))
    matrix=np.linalg.qr(g.normal(size=(16,16)))[0]
    new=np.zeros(20,bool);new[0]=True
    new[g.choice(np.arange(1,16),rank-1,replace=False)]=True
    noisy=np.zeros(20,bool)
    for group in [new,~new]:
        noisy[g.choice(np.flatnonzero(group),group.sum()//2,replace=False)]=True
    units=[Space(k,matrix[:rank].T if k=='Given' else np.eye(16) if k=='Full' else np.empty((16,0))) for k in ['Evidence','Surprise','Always','Three','Given','Full']]
    def samples(w,n,noise):
        u=g.normal(size=(n,16))
        x=u@matrix+g.normal(0,.025,u.shape)
        a=g.choice([-1,1],n)
        y=a*(u[:,:len(w)]@w)+g.normal(0,noise,n)
        return x,a,y
    def direction(n):
        v=g.normal(size=n)
        return v/np.linalg.norm(v)
    logs=[];tests=[];initial=[]
    for i in range(20):
        n=new[:i+1].sum()
        w=np.eye(n)[-1] if new[i] else direction(n)
        x,a,y=samples(w,2560,.8 if noisy[i] else .08)
        label=a*y
        logs.append([m.learn(x[:1024],label[:1024],x[1024:1536],label[1024:1536]) for m in units])
        x,a,y=x[1536:],a[1536:],y[1536:]
        tests.append((x,a,y))
        initial.append(np.stack([m.predict(x,i)*a for m in units],1))
    scores=[];examples=[];drift=np.zeros(6)
    for i in range(24):
        if i<20:
            x,a,y=tests[i]
            p=np.stack([m.predict(x,i)*a for m in units],1)
            drift=np.maximum(drift,abs(initial[i]-p).max(0))
        else:
            x,a,y=samples(direction(rank),1088,.08)
            def transfer(m):
                z=bias(x@m.U)
                return a[64:]*(z[64:]@fit(z[:64],(a*y)[:64]))
            p=np.stack([transfer(m) for m in units],1)
            x,a,y=x[64:],a[64:],y[64:]
        loss=(p-y[:,None])**2
        scores.append(loss.mean(0))
        group=[]
        for t in [0,loss[:,0].argmax()]:
            group.append(dict(x=x[t],action=a[t],truth=y[t],pred=p[t],loss=loss[t],codes=[x[t]@m.U for m in units]))
        examples.append(group)
    add=np.array(logs)[:,:,4]
    width=add.sum(0);width[-2:]=[rank,16]
    old=np.mean(scores[:20],0);future=np.mean(scores[20:],0)
    gates=[abs(width[0]-rank)<=1,add[new,0].sum()>=rank-1,add[~new,0].sum()<=1,old[0]<=old[5]+.04,future[0]<=future[4]+.04,drift[0]<=1e-10]
    return dict(seed=seed,rank=rank,new=new,noisy=noisy,logs=logs,score=scores,width=width,old=old,future=future,drift=drift,gates=gates,passes=bool(all(gates)),prefer=bool(width[0]+2<=width[1] and old[0]<=old[1]+.04 and future[0]<=future[1]+.04),examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35900,35920)],default=lambda x:x.tolist(),allow_nan=False))
