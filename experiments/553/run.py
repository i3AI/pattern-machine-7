from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r553.memory import memory,query,Unit
order=[0,1,2,0,3,1,4,2,5,0,6,3,7,4]
def world(k,d):
    r=np.random.default_rng([553,k,d])
    stiffness=r.uniform(.04,.28,d)
    maps=r.normal(size=(9,d,16))/np.sqrt(d)
    length=r.integers(73,112,len(order))
    context=np.repeat(order,length)
    q=v=np.zeros(d);y=[]
    for c in context:
        v=.95*v-stiffness*q+.04*(np.roll(q,1)+np.roll(q,-1)-2*q)+r.normal(0,.09,d)
        q=q+v
        y.append(np.stack([q@maps[8],2.5*v@maps[c]])+r.normal(0,.06,(2,16)))
    return np.array(y),context,np.r_[0,np.cumsum(length)[:-1]]
def pairs(y,t):
    return query(y[t-1:t+1].transpose(1,0,2))[::-1]
def oracle(y,c):
    units=[Unit(np.zeros((2,8,16))) for _ in range(8)]
    for t in range(2,len(y)):
        u=units[c[t]]
        if c[t]==c[t-2]:
            ticket=u.issue(pairs(y,t-1)[:,None],np.zeros((2,1,16)))
            u.observe(ticket,y[t,:,None])
        yield u.w
def run(k,d):
    y,c,starts=world(k,d)
    asks={int(s)+off:(l,b) for l,s in enumerate(starts) if l>=3 for b,off in enumerate([6,55])}
    data=[];samples=[];worst={};traces=[]
    for (t,(maps,w)),correct in zip(memory(y),oracle(y,c)):
        if t not in asks:continue
        l,b=asks[t];new=int(order[l] not in order[:l])
        X=np.stack([pairs(y,i) for i in range(t,t+8)]).transpose(1,0,2)
        P=X[None]@np.concatenate([maps,correct[None],np.zeros_like(correct[None])])
        Y=y[t+1:t+9].transpose(1,0,2)
        losses=((P-Y)**2).mean((2,3)).T
        saved=np.arange(t//32*32-1,-1,-32)[:40] if (t+1)%32 else np.arange(t,t-40*32,-32)
        saved=saved[saved>=0]
        assert len(saved)==len(w)-1
        same=c[saved]==c[t]
        mass=w[1:][same].sum(0);uniform=same.sum()/len(w)
        traces.append(dict(t=t,l=l,b=b,new=new,w=w,age=t-saved,same=same,loss=losses,mass=mass,uniform=uniform))
        for j in range(2):
            data.append([new,b,j,*losses[j],mass[j]-uniform])
            e=dict(t=t,l=l,b=b,j=j,w=w[:,j],age=t-saved,same=same,x=y[t-1:t+1,1-j],message=X[j,0],out=P[:,j,0],target=Y[j,0])
            if l in (3,4,13):samples.append(e)
            bad=losses[j,0]-losses[j,1]
            if j not in worst or worst[j][0]<bad:worst[j]=bad,e
    a=np.array(data);cost=[];mass=[]
    for new in (0,1):
        for b in (0,1):
            for j in (0,1):
                g=a[(a[:,:3]==[new,b,j]).all(1)]
                cost.append(g[:,3:-1].mean(0));mass.append(g[:,-1].mean())
    return dict(seed=k,d=d,starts=starts,cost=cost,mass=mass,traces=traces,samples=samples+[worst[j][1] for j in (0,1)],win=[cost[j][0]<cost[j][1] for j in (0,1)])
def estimate(rows):
    draws=np.random.default_rng([553,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (3,9) for i in range(8)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c],
        mass=[stat(np.array([r['mass'][i] for r in rows if r['d']==d])) for d in (3,9) for i in range(8)],
        known=[stat(x[:,1]-x[:,4]) for x in c])
if __name__=='__main__':
    rows=[run(k,d) for d in (3,9) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

