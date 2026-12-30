from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r543.context import act
prev=importlib.import_module('experiments.541.run')
def switches(k):
    a=np.ones((3,384,8));a[0,192:]=-1
    a[1,192:,np.random.default_rng([543,k]).choice(8,4,replace=False)]=-1
    return a
def run(k,d):
    _,args=prev.inputs(k,d);init,E,bg,q=args[:4]
    cases=[]
    for rev in switches(k):
        runs=[list(act(init,E,bg,q,rev,j)) for j in range(4)]
        def stack(i):return np.array([[v[i] for v in r] for r in runs]).T
        actions=stack(1);sources=stack(3);gains=stack(4)
        hits=np.array([[e[2]@q[e[0]] for e in r] for r in runs]).T
        loss=np.column_stack([(hits-.04)**2,np.full(384,.0016)])
        first=[]
        for u in actions.T:
            ids=np.unique(u[192:]%8,return_index=True)[1]+192
            first.append(sorted(int(i) for i in ids if i>192))
        cost=[loss[s].mean(0) for s in [slice(192,208),slice(192,None),slice(288,None),slice(192)]]
        cost.append(np.array([loss[v,j].mean() if v else None for j,v in enumerate(first)]+[.0016]))
        examples=[]
        for t in [192,195,207,360,192+int(loss[192:,0].argmax())]:
            e={name:np.array([r[t][i].reshape(28,28) for r in runs]) for name,i in [('previous',5),('prediction',6),('actual',2),('display',7)]}
            examples.append(dict(t=t,reference=bg[t,0].reshape(28,28),goal=q[t].reshape(28,28),**e))
        cases.append(dict(cost=cost,actions=actions,sources=sources,gains=gains,hits=hits,first=first,examples=examples,reverse=rev[-1]))
    return dict(seed=k,d=d,cases=cases,win=cases[0]['cost'][0][0]<cases[0]['cost'][0][1])
def estimate(rows):
    idx=np.random.default_rng([543,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cases'][i]['cost'][j] for r in rows if r['d']==d]) for d in (2,6) for i in range(3) for j in range(5)]
    return dict(cost=[x.mean(0) for x in c],effects=[[[stat(a-x[:,m]) for a in x.T] for m in [0,2]] for x in c])
if __name__=='__main__':
    rows=[run(k,d) for d in (2,6) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
