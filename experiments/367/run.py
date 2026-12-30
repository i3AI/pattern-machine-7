from pathlib import Path
import json,sys,itertools,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.branches_v1 import Common,bank,predict,merge,projection,representation,features,choose,fit,products
from transferworlds import flight,sound,panel,middle

def record(p,q,y,pred,loss,matrices):
    return [dict(x=p[i].reshape(9,5)[:-1,-1],action=p[i,-5:-1],other=q[i,:-1],truth=y[i],pred=pred[i],loss=loss[i],codes=[p[i]@u for u in matrices]) for i in (0,loss[:,0].argmax())]
def run(seed):
    g=np.random.default_rng([seed,367])
    net=Common(seed)
    f,ft,goal,land=flight(seed)
    s,st,snew=sound(seed+100000)
    b,bt,bnew=panel(seed+200000)
    val={}
    for i in list(itertools.permutations(range(3)))[(seed-36700)%6]:
        for name,data in [f,s,b][i].items():
            n=len(data[0])*3//4
            net.update(name,*(x[:n] for x in data))
            val[name]=tuple(x[n:] for x in data)
    pairs,costs=merge(net,val)
    banks=[bank(net,pair) for pair in (pairs[np.argmin(costs)],('A','B'),pairs[g.integers(10)])]
    old=[];examples=[]
    for tag,name,(p,q,y) in ft+st+bt:
        u=[mat[next(i for i,t in enumerate(groups) if name in t)] for groups,mat in banks]+[projection(net,[name])]
        pred=np.stack([predict(net,name,m,p,q) for m in u],1)
        loss=((pred-y[:,None])**2).sum(2)
        old.append(loss.mean(0));examples.append(record(p,q,y,pred,loss,u))
        if name=='Far':
            choices=((pred.reshape(len(goal),9,4,2)-goal[:,None,None])**2).sum(3).argmin(1)
            landing=((land[np.arange(len(goal))[:,None],choices]-goal[:,None])**2).sum(2).mean(0)
    new=[];routes=[];trials=[]
    for j,(train,test) in enumerate([middle(seed),snew,bnew]):
        P,Q,Y=train;p,q,y=test
        assert len(Y)==64
        chosen,errors=choose(train,banks[0][1])
        trials.append(errors)
        family=[('Near','Far'),('Sound',),('A','B')][j]
        given=[i for i,t in enumerate(banks[1][0]) if set(t)&set(family)]
        random=g.choice(4,2,replace=False)
        subsets=[chosen,given,random]
        routes.append(subsets)
        mats=[representation(item[1],route) for item,route in zip(banks,subsets)]+[representation(banks[0][1],range(4))]
        out=[features(p,q,m)@fit(features(P,Q,m),Y) for m in mats]
        scratch=Common(seed)
        scratch.update('new',P,Q,Y)
        ind=projection(scratch,['new'])
        out.extend([predict(scratch,'new',m,p,q) for m in [np.eye(45),ind]])
        pred=np.stack(out,1);loss=((pred-y[:,None])**2).sum(2)
        new.append(loss.mean(0))
        examples.append(record(p,q,y,pred,loss,mats+[np.eye(45),ind]))
    old=np.array(old);new=np.array(new)
    a,h,r,t,s,i=new.T
    gates=[np.all(old[:,0]<=1.5*old[:,3]+.01),landing[0]<=1.15*landing[3]+.02,np.all(a<=1.5*h+.01),np.all(a<=1.25*t+.01),np.sum(a<=.75*np.minimum(s,i))>=2]
    return dict(seed=seed,old=old,new=new,pairs=pairs,costs=costs,groups=[b[0] for b in banks],routes=routes,trials=trials,landing=landing,examples=examples,gates=gates,retains=bool(all(gates[:2])),passes=bool(all(gates)))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(36700,36720)],default=lambda x:x.tolist(),allow_nan=False))
