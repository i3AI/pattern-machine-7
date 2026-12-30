from pathlib import Path
import itertools,sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'367')]
from transferworlds import flight,sound,panel,middle
from pm7.branches_v1 import Common,merge,bank,representation,features,choose
from pm7.alternatives_v1 import late,regress

def run(seed):
    net=Common(seed)
    f,ft,_,_=flight(seed)
    s,st,snew=sound(seed+100000)
    b,bt,bnew=panel(seed+200000)
    val={}
    for i in list(itertools.permutations(range(3)))[(seed-36800)%6]:
        for name,data in [f,s,b][i].items():
            n=len(data[0])*3//4
            net.update(name,*(x[:n] for x in data))
            val[name]=tuple(x[n:] for x in data)
    pairs,costs=merge(net,val)
    groups,U=bank(net,pairs[np.argmin(costs)])
    def old():
        return [p@U[next(i for i,g in enumerate(groups) if name in g)] for _,name,(p,q,y) in ft+st+bt]
    saved=old()
    random=np.linalg.qr(np.random.default_rng([seed,368]).normal(size=(8,4)))[0]
    routes=[*itertools.combinations(range(4),1),*itertools.combinations(range(4),2)]
    scores=[];examples=[];logs=[]
    for train,test in [middle(seed),snew,bnew]:
        P,Q,Y=train;p,q,y=test
        outputs=[];codes=[];choices=[];losses=[];width=[];sizes=[]
        for mode in ['Early','Alternatives','Compress','Random','Raw']:
            def design(x,b,h):
                if mode=='Early':return features(x,b,h),x@h
                return late(x,b,h,mode)
            options=[representation(U,r) for r in routes] if mode not in ('Random','Raw') else [random]
            errors=[]
            for u in options:
                a,_=design(P,Q,u)
                errors.append(((regress(a[:32],Y[:32],a[32:])-Y[32:])**2).sum())
            i=int(np.argmin(errors))
            if mode=='Early':
                expected,cost=choose(train,U)
                assert routes[i]==expected and np.allclose(cost,errors)
            z,_=design(P,Q,options[i])
            t,code=design(p,q,options[i])
            outputs.append(regress(z,Y,t))
            codes.append(code)
            choices.append(routes[i] if len(options)>1 else [])
            losses.append(min(errors))
            width.append(code.shape[1]+4*(mode!='Early'))
            sizes.append(z.shape[1])
        chosen=0 if losses[0]<=losses[2] else 2
        logs.append(dict(routes=choices,validation=losses,width=width,features=sizes,chosen=chosen))
        pred=np.stack(outputs+[outputs[chosen]],1)
        loss=((pred-y[:,None])**2).sum(2)
        scores.append(loss.mean(0))
        examples.append([dict(x=p[i].reshape(9,5)[:-1,-1],action=p[i,-5:-1],other=q[i,:-1],truth=y[i],pred=pred[i],loss=loss[i],codes=[z[i] for z in codes]) for i in [0,loss[:,5].argmax(),(loss[:,0]-loss[:,2]).argmax()]])
    assert all(np.array_equal(a,b) for a,b in zip(saved,old()))
    S=np.array(scores)
    def gate(j):
        return [S[2,j]<=.5*S[2,0],S[2,j]<=1.25*S[2,4]+.003,np.all(S[:2,j]<=1.25*S[:2,0]+.01),np.sum(S[:,j]<=.75*S[:,3])>=2]
    gates=[gate(j) for j in [1,2,5]]
    return dict(seed=seed,groups=groups,score=S,examples=examples,logs=logs,gates=gates,alternatives=bool(all(gates[0])),compress=bool(all(gates[1])),conditional=bool(all(gates[2])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(36800,36820)],default=lambda x:x.tolist(),allow_nan=False))
