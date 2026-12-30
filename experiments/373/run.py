from pathlib import Path
import sys,itertools,json,numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'367')]
from stream import flight,sound,panel
from pm7.branches_v1 import Common,bank,predict,merge,features,representation
from pm7.alternatives_v1 import late,regress
from pm7.recruit_v1 import Library

def run(seed):
    net=Common(seed);val={}
    f,ft,F=flight(seed)
    s,st,train,S=sound(seed+100000)
    b,bt,B=panel(seed+200000)
    for i in list(itertools.permutations(range(3)))[(seed-37300)%6]:
        for name,data in [f,s,b][i].items():
            n=len(data[0])*3//4
            net.update(name,*(x[:n] for x in data))
            val[name]=tuple(x[n:] for x in data)
    pairs,costs=merge(net,val);groups,U=bank(net,pairs[np.argmin(costs)])
    routes=[*itertools.combinations(range(4),1),*itertools.combinations(range(4),2)]
    def design(p,q,mode,u):
        return features(p,q,u) if mode==0 else late(p,q,u,'Compress')[0]
    P,Q,Y=train
    candidates=[]
    for m in range(2):
        for route in routes:
            u=representation(U,route)
            X=design(P,Q,m,u)
            candidates.append((((regress(X[:32],Y[:32],X[32:])-Y[32:])**2).sum(),m,u,X))
    _,m,u,X=min(candidates,key=lambda a:a[0])
    def forecast(d,p,q):
        out=[]
        for name in [('Near','Far'),('Sound','New'),('A','B')][d]:
            if name=='New':v=regress(X,Y,design(p,q,m,u))
            else:v=predict(net,name,U[next(i for i,g in enumerate(groups) if name in g)],p,q)
            out.append(v)
        return np.stack(out,1)
    from pm7.feedback_v1 import history,transfer
    rng=np.random.default_rng([seed,373])
    data=[];training=[];periods=[]
    for j,(p,q,y) in enumerate([F,S,B]):
        assert len(np.unique(p,axis=0))==1536
        c=forecast(j,p,q)
        T=rng.uniform(44,72);periods.append(T)
        weight=.5+.48*np.sin(rng.uniform(0,2*np.pi)+np.arange(len(p))*2*np.pi/T)
        twins=[]
        for k,w in enumerate([weight,rng.permutation(weight)]):
            target=y[:,0]+w[:,None]*(y[:,1]-y[:,0])
            h,s=history(c,target)
            assert np.allclose(h[-1,-1],s[-13:-9].mean())
            if not k:
                d=c[40:,1]-c[40:,0];r=target[40:]-c[40:,0]
                training.append((h,s,np.pad(d,((0,0),(0,2-d.shape[1]))),np.pad(r,((0,0),(0,2-r.shape[1])))))
            twins.append((p[40:],q[40:],h,c[40:],target[40:],w[40:]))
        data.append(twins)
    from pm7.fusion_v1 import Fusion
    scores=[];examples=[];logs=[]
    for j,(p,q,ys) in enumerate([F,S,B]):
        train=[a for i,a in enumerate(training) if i!=j]
        c=forecast(j,p,q)
        w=.5+.48*np.sin(rng.uniform(0,2*np.pi)+np.arange(len(p))*2*np.pi/periods[j])
        cell=np.repeat(np.concatenate([rng.permutation(4) for _ in range(2)]),192)
        for i in range(0,1536,192):
            if cell[i]>=2:rng.shuffle(w[i:i+192])
        y=ys[:,0]+w[:,None]*(ys[:,1]-ys[:,0])
        from pm7.disagreement_v1 import Disagreement
        sd=np.where(cell%2,.90,.10)
        mean=w+rng.normal(size=len(p))*sd/2
        z=rng.normal(size=(len(p),4));z-=z.mean(1)[:,None]
        h,s=history(c,y)
        prior=transfer(train,h)[:,0]
        scores.append([]);examples.append([]);logs.append([])
        for scale in [sd,np.full(len(p),.10)]:
            taps=mean[:,None]+z*scale[:,None]
            assert np.allclose(taps.mean(1),mean)
            detector=Disagreement()
            classes=np.array([detector.observe(x) for x in taps])
            spread=taps.std(1)
            assert np.array_equal(classes[1:],spread[1:]>spread.cumsum()[:-1]/np.arange(1,len(p)))
            models=[Fusion() for _ in range(4)]
            weights=[];reliance=[]
            for t in range(40,len(p)):
                a=np.clip(mean[t],0,1);b=prior[t-40]
                out=[m.step(bit,a,.5 if i==2 else b,c[t],y[t]) for i,(m,bit) in enumerate(zip(models,[classes[t],0,classes[t],cell[t]%2]))]
                weights.append([v[0] for v,u in out]+[a,b])
                reliance.append([u for v,u in out])
            weights=np.array(weights)
            pred=c[40:,0,None]+weights[:,:,None]*(c[40:,1,None]-c[40:,0,None])
            loss=((pred-y[40:,None])**2).sum(2)
            scores[-1].append(loss.mean(0))
            logs[-1].append(np.column_stack([cell[40:],classes[40:],reliance,loss]).round(10))
            examples[-1].append([dict(t=int(i+40),cell=int(cell[i+40]),x=p[i+40].reshape(9,5)[:-1,-1],action=p[i+40,-5:-1],other=q[i+40,:-1],readers=c[i+40],history=h[i],weights=weights[i],taps=taps[i+40],inferred=int(classes[i+40]),pred=pred[i],truth=y[i+40],loss=loss[i]) for i in [*[np.where(cell[40:]==u)[0][100] for u in range(4)],loss[:,0].argmax()]])
        assert np.array_equal(np.array(logs[-1])[0,:,[7,9,10,11]],np.array(logs[-1])[1,:,[7,9,10,11]])
    v=np.array(scores)
    gates=np.stack([v[:,:,0]<=.9*v[:,:,1],v[:,:,0]<=.9*v[:,:,2],v[:,:,0]<=1.10*v[:,:,3]+.001],2)
    return dict(seed=seed,periods=periods,score=scores,examples=examples,log=logs,gates=gates,passes=bool(gates[:,0].all()),shared=bool(gates[:,1].all()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(37300,37320)],default=lambda x:x.tolist(),allow_nan=False))
