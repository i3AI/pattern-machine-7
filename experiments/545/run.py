from pathlib import Path
import sys,json,numpy as np,importlib,itertools
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r545.control import act
old=importlib.import_module('experiments.544.run')
def inputs(k,d):
    train,truth,random,*_=old.practice(k,d)
    T,peer,state,last,*_=old.study(*train)
    E,bg=train[1:3];r=np.random.default_rng([545,k])
    grid=old.prev.old.prev.parent.grid
    point=r.integers(28,size=(48,1,1,2))
    a=(((grid-point)%28)<7).all(-1).astype(float)
    q=np.repeat((a-np.roll(a,14,2)).reshape(48,-1)/49,8,axis=0)
    pairs=np.array([[i,j] for i,j in enumerate(truth) if i<j])
    flip=np.ones((3,6,8))
    for i,p in enumerate(r.permutation(list(itertools.combinations(range(4),2)))[:3]):
        flip[0,2*i+1,pairs[p].ravel()]=-1
        flip[1,2*i+1,pairs[np.arange(4),r.integers(2,size=4)]]=-1
    return (T,state,last,E,bg,q),[peer,None,random,truth,None],np.repeat(flip,64,axis=1)
def run(k,d):
    args,peers,flips=inputs(k,d);cases=[]
    for f in flips:
        runs=[list(act(*args,f,p,j==4)) for j,p in enumerate(peers)]
        actions=np.array([[a[0] for a in v] for v in runs]).T
        hits=np.array([[a[1]@q for a,q in zip(v,args[-1])] for v in runs]).T
        loss=np.column_stack([(hits-.04)**2,np.full(384,.0016)])
        t=np.arange(384);slices=[t>=0,(t//64)%2==1,(t>=64)&(t%64<8),t%64>=32,(t>=128)&(t//64%2==0)]
        cost=[loss[s].mean(0) for s in slices]
        coverage=[[np.unique(a%8).size for a in actions[s].T] for s in slices]
        examples=[]
        for i in (0,64,69,128,360,int(loss[:,0].argmax())):
            e={key:np.stack([a[i][j].reshape(28,28) for a in runs]) for key,j in dict(actual=1,previous=2,prediction=3,display=4).items()}
            examples.append(dict(t=i,reference=args[4][i,0].reshape(28,28),goal=args[-1][i].reshape(28,28),gain=[a[i][5] for a in runs[:4]],**e))
        cases.append(dict(flip=f[::64],actions=actions,hits=hits,cost=cost,coverage=coverage,examples=examples))
    return dict(seed=k,d=d,peer=peers[0],truth=peers[3],cases=cases,win=cases[0]['cost'][0][0]<cases[0]['cost'][0][1])
def estimate(rows):
    idx=np.random.default_rng([545,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[idx].mean(1),[.025*100,.975*100]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cases'][i]['cost'][j] for r in rows if r['d']==d]) for d in (2,6) for i in range(3) for j in range(5)]
    return dict(cost=[x.mean(0) for x in c],effects=[[[stat(a-x[:,m]) for a in x.T] for m in [0,3]] for x in c],coverage=[np.mean([r['cases'][i]['coverage'][j] for r in rows if r['d']==d],0) for d in (2,6) for i in range(3) for j in range(5)])
if __name__=='__main__':
    rows=[run(k,d) for d in (2,6) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
