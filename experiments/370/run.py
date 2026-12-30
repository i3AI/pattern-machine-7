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
    for i in list(itertools.permutations(range(3)))[(seed-37000)%6]:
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
    rng=np.random.default_rng([seed,370])
    order=[(int(d),v) for v in range(6) for d in rng.permutation(3)]
    checks=[];scores=[];examples=[];events=[];records=[]
    for d,(p,q,ys) in enumerate([F,S,B]):
        base=forecast(d,p,q)
        designs=[design(p,q,mode,representation(U,r)) for mode in [0,1] for r in routes]
        times=np.concatenate([np.arange(t*256,(t+1)*256) for t,(domain,v) in enumerate(order) if d==domain])
        noisy=ys[:,1]+rng.normal(0,.40,ys[:,1].shape)
        assert len(np.unique(p,axis=0))==1536
        dc=[];ds=[];de=[];dr=[];dv=[]
        for twin in [0,1]:
            lib=Library(base,designs)
            named=None;out=[];chosen=[];n=0
            rule=np.repeat([0,1,2,0,2,1],256)
            truth=ys[np.arange(len(p)),rule].copy()
            if twin:truth[rule==2]=noisy[rule==2]
            for i,t in enumerate(times):
                while n<i and times[n]+8<t:
                    prev=len(lib.bank)
                    lib.reveal(n,truth[n])
                    if len(lib.bank)>prev:dv.append([twin,n+1,i])
                    n+=1
                    if not twin and n==576:named,_=lib.fit(np.arange(512,576),truth[512:576])
                assert n==np.searchsorted(times,t-8)
                pred,c=lib.predict(i)
                pred.append(base[i,0] if rule[i]==0 else named[i] if rule[i]==2 and named is not None else base[i,1])
                out.append(pred);chosen.append(c)
            while n<len(p):
                lib.reveal(n,truth[n]);n+=1
            out=np.array(out)
            loss=((out-truth[:,None])**2).sum(2)
            ds.append(np.stack([loss.reshape(6,256,4)[:,a:b].mean(1) for a,b in [(0,8),(32,64),(128,256)]],1))
            dc.append(lib.checks);dr.append(chosen)
            de.append([dict(i=int(i),x=p[i].reshape(9,5)[:-1,-1],action=p[i,-5:-1],other=q[i,:-1],truth=truth[i],pred=out[i],loss=loss[i],old=base[i]) for i in [512,767,1024,1088,1279,1024+loss[1024:1280,0].argmax()]])
        checks.append(dc);scores.append(ds);events.append(dv);examples.append(de);records.append(dr)
    stats=np.array(scores)
    gates=[]
    for j,z in enumerate(stats):
        added=[[c[0] for c in twin if c[4]] for twin in checks[j]]
        a,c,r,k=z[0,4,2];old=z[0,[0,1,3,5],2].mean(0)
        gates.append([len(added[0])==1 and 512<added[0][0]<=768,not added[1],a<=1.5*k+.01,a<=.5*c,old[0]<=1.25*old[3]+.01])
    return dict(seed=seed,order=order,checks=checks,events=events,score=stats,examples=examples,chosen=records,gates=gates,passes=bool(np.all(gates)),beats=bool(np.all(stats[:,0,4,1,0]<=.75*stats[:,0,4,1,2])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(37000,37020)],default=lambda x:x.tolist(),allow_nan=False))
