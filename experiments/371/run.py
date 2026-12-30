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
    for i in list(itertools.permutations(range(3)))[(seed-37100)%6]:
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
    rng=np.random.default_rng([seed,371])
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
    scores=[];examples=[]
    for j,twins in enumerate(data):
        train=[a for i,a in enumerate(training) if i!=j]
        scores.append([]);examples.append([])
        for p,q,h,c,y,w in twins:
            weights=np.column_stack([transfer(train,h),w])
            pred=c[:,0,None]+weights[:,:,None]*(c[:,1,None]-c[:,0,None])
            loss=((pred-y[:,None])**2).sum(2)
            scores[-1].append(loss.mean(0))
            examples[-1].append([dict(t=int(i+40),x=p[i].reshape(9,5)[:-1,-1],action=p[i,-5:-1],other=q[i,:-1],readers=c[i],history=h[i],weights=weights[i],pred=pred[i],truth=y[i],loss=loss[i]) for i in [0,50,150,500,loss[:,0].argmax()]])
    a=np.array(scores)[:,0]
    gates=np.column_stack([a[:,0,None]<=.8*a[:,1:4],a[:,0]<=1.25*a[:,4]+.001])
    return dict(seed=seed,periods=periods,score=scores,examples=examples,gates=gates,passes=bool(gates.all()),beats=bool(np.all(a[:,0]<=.9*a[:,4])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(37100,37120)],default=lambda x:x.tolist(),allow_nan=False))
