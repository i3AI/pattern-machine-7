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
    for i in list(itertools.permutations(range(3)))[(seed-37200)%6]:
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
    rng=np.random.default_rng([seed,372])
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
        sensor=np.clip(w+rng.normal(size=len(p))*np.where(cell%2,.45,.05),0,1)
        h,s=history(c,y)
        prior=transfer(train,h)[:,0]
        model=Fusion()
        a,b=zip(*(model.step(cell[t]%2,sensor[t],prior[t-40],c[t],y[t]) for t in range(40,len(p))))
        a=np.array(a);b=np.array(b)
        pred=c[40:,0,None]+a[:,:,None]*(c[40:,1,None]-c[40:,0,None])
        loss=((pred-y[40:,None])**2).sum(2)
        t=np.arange(40,1536);k=cell[t]
        early=(t%192<32)|((t>=40)&(t<72))
        masks=[np.ones(len(t),bool)]+[(k==z)&m for m in [early,t%192>=96] for z in range(4)]
        scores.append([loss[m].mean(0) for m in masks])
        logs.append(np.column_stack([k,b,loss]).round(10))
        examples.append([dict(t=int(i+40),cell=int(k[i]),x=p[i+40].reshape(9,5)[:-1,-1],action=p[i+40,-5:-1],other=q[i+40,:-1],readers=c[i+40],history=h[i],weights=a[i],feedback=b[i],pred=pred[i],truth=y[i+40],loss=loss[i]) for i in [*[np.where(k==z)[0][100] for z in range(4)],loss[:,0].argmax()]])
    v=np.array(scores)
    def test(i):
        return np.column_stack([v[:,0,i]<=.9*v[:,0,1],v[:,0,i]<=.9*v[:,0,2],v[:,7,i]<=1.15*v[:,7,1]+.001,v[:,6,i]<=.85*v[:,6,1]])
    gates=np.column_stack([test(0),v[:,0,0]<=1.1*v[:,0,4]+.001])
    return dict(seed=seed,periods=periods,score=scores,examples=examples,log=logs,gates=gates,passes=bool(gates.all()),direct=bool(test(4).all()),beats=bool(np.all(v[:,0,0]<=.9*v[:,0,3])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(37200,37220)],default=lambda x:x.tolist(),allow_nan=False))
