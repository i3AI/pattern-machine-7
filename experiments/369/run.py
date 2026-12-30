from pathlib import Path
import sys,itertools,json,numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'367')]
from transferworlds import flight,sound,panel
from pm7.branches_v1 import Common,bank,predict,merge,features,representation
from pm7.alternatives_v1 import late,regress
from pm7.recall_v1 import Recall

def run(seed):
    net=Common(seed);val={}
    f,ft,_,_=flight(seed)
    s,st,(train,room)=sound(seed+100000)
    b,bt,_=panel(seed+200000)
    for i in list(itertools.permutations(range(3)))[(seed-36900)%6]:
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
    rng=np.random.default_rng([seed,369])
    order=[]
    for _ in range(4):
        for d in rng.permutation(3):
            j=rng.integers(2)
            order.extend([(int(d),int(j)),(int(d),int(1-j))])
    stream=[]
    ids=[rng.permutation(2048)[:1024] for _ in range(3)]
    pos=[0]*3
    for d,j in order:
        i=ids[d][pos[d]:pos[d]+128];pos[d]+=128
        if d==0:i=i*9+rng.integers(9,size=len(i))
        data=[(ft[0][2],ft[1][2]),(st[0][2],room),(bt[0][2],bt[2][2])][d][j]
        p,q,y=[z[i] for z in data]
        cand=forecast(d,p,q)
        x=features(p,q,np.column_stack(U))
        stream.extend([(d,j,p[t],q[t],x[t],cand[t],y[t],int(i[t])) for t in range(128)])
    for d in range(3):
        assert len({(h[-1]//9 if d==0 else h[-1]) for h in stream if h[0]==d})==1024
    memory=[Recall() for _ in range(3)]
    log=[];examples=[]
    for t,(d,j,p,q,x,c,y,idx) in enumerate(stream):
        choose,pred=memory[d].predict(c,x)
        pred=np.vstack([pred,c[j]])
        loss=((pred-y)**2).sum(1)
        log.append([d,j,choose,*loss,*((c-y)**2).sum(1)])
        if t%128 in (0,8,16,32,127):
            examples.append(dict(t=t,x=p.reshape(9,5)[:-1,-1],action=p[-5:-1],other=q[:-1],candidates=c,pred=pred,truth=y,loss=loss))
        if t>=8:
            h,_,_,_,z,a,b,_=stream[t-8]
            memory[h].feedback(a,z,b)
    for d in range(3):
        a=[r for r in stream if r[0]==d]
        assert np.allclose(forecast(d,np.stack([r[2] for r in a]),np.stack([r[3] for r in a])),np.stack([r[5] for r in a]))
    L=np.array(log).reshape(24,128,9)
    stats=[];delays=[]
    for d in range(3):
        z=L[L[:,0,0]==d]
        score=[]
        for i,k in [(0,8),(8,32),(32,128)]:
            r=z[:,i:k]
            score.append([np.mean(r[:,:,1]==r[:,:,2]),*r[:,:,3:7].mean((0,1))])
        stats.append(score)
        delays.append([next((i for i in range(127) if np.all(a[i:i+2,1]==a[i:i+2,2])),128) for a in z[1::2]])
    acc,a,b,c,k=np.array(stats)[:,2].T
    gates=np.stack([acc>=.9,a<=1.25*k+.01,a<=.75*b,a<=.75*c])
    return dict(seed=seed,log=log,stats=stats,examples=examples,delays=delays,gates=gates,passes=bool(gates.all()),accurate=bool(gates[0].all()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(36900,36920)],default=lambda x:x.tolist(),allow_nan=False))
