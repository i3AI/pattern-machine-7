from pathlib import Path
import json,sys
from importlib import import_module
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r456.relations import *
from pm7.integrated.r457.questions import *
world=import_module('experiments.456.run').world
names=['Greedy','Random','Fixed','Base','Flat','Full','Exact']
def run(seed):
    rng,e,b,walks=world(seed)
    wa,wb=[train(*v) for v in walks]
    s=np.arange(24);t=graph_paths(s,e)
    g=graph_signature(e).astype(bool);true=g[t[:,:13],:12]
    u,a=walks[0]
    seen=(norm(u[:-1])@norm(b[0]).T).argmax(1)
    assert np.array_equal(e[seen[:-1],a[:-1]],seen[1:])
    data=bank(u[:-1],wa)
    qs=[questions(data,k,seed) for k in names[:3]]+[roots,None,None,questions(true[seen],'Exact',seed)]
    codes=[read(true,q) if q else g[:,:j] for q,j in zip(qs,[0,0,0,0,24,39,0])]
    start,goal=np.where((t[:,13:,None]==s).any(1)&~(t[:,:13,None]==s).any(1))
    x=b[1,start]+.2*rng.normal(size=(len(goal),48));y=b[0,goal]+.2*rng.normal(size=x.shape)
    dest=roll(x,wb,4)
    def features(z,w):
        f=bank(z,w);h=signature(z,w).astype(bool)
        return [read(f,q) for q in qs[:4]]+[h[:,:24],h]
    ga=features(y,wa)+[codes[-1][goal]]
    gb=[np.concatenate(chunk).reshape(len(goal),121,-1) for chunk in zip(*(features(z.reshape(-1,48),wb) for z in np.array_split(dest,24)))]+[codes[-1][t[start]]]
    idx=np.stack([(h!=j[:,None]).sum(2).argmin(1) for h,j in zip(gb,ga)],1)
    end=np.take_along_axis(t[start],idx,1)
    score=(end==goal[:,None]).mean(0)
    v,r,f,d,l,h,o=score
    ex=[]
    for i in sorted(set([0,len(goal)//2,len(goal)-1,*np.where(end[:,0]!=goal)[0][:1]])):
        ex.append(dict(i=i,x=x[i],y=y[i],target=[z[i] for z in ga],output=[z[i,k] for z,k in zip(gb,idx[i])],
                       forecast=dest[i,idx[i,:6]],actual=b[1,end[i,:6]]))
    return dict(seed=seed,edges=e,start=start,goal=goal,idx=idx,end=end,score=score,qs=qs,examples=ex,
                unique=[len(np.unique(z,axis=0)) for z in codes],passes=v>=.8 and v>=o-.1 and v>=d+.15,
                selection=v>=max(r,f)+.05 and v>=l,viable=o>=.8)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(seed) for seed in range(45700,45720)],default=lambda x:x.tolist(),allow_nan=False))
