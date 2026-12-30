from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r456.relations import *
names=['Return','One','Frequency','Scrambled','Raw','Separate','Count','Ideal']
def world(seed):
    r=np.random.default_rng(seed)
    while True:
        edges=np.stack([r.permutation(24) for _ in range(3)],1)
        seen={0}
        for _ in range(23):seen.update(edges[list(seen)].ravel())
        if len(seen)==24:break
    views=r.choice([-1.,1.],size=(2,24,48))
    walks=[]
    for view in views:
        a=r.integers(3,size=4096)
        states=[r.integers(24)]
        for k in a:states.append(edges[states[-1],k])
        walks.append((view[states]+.2*r.normal(size=(4097,48)),a))
    return r,edges,views,walks

def run(seed):
    r,edges,views,walks=world(seed)
    wa,wb=[train(*v) for v in walks];ca,cb=[Count(*v) for v in walks]
    loc=np.arange(24);routes=graph_paths(loc,edges)
    start,goal=np.where((routes[:,13:,None]==loc).any(1)&~(routes[:,:13,None]==loc).any(1))
    ids=routes[start]
    x=views[1,start]+.2*r.normal(size=(len(start),48))
    y=views[0,goal]+.2*r.normal(size=x.shape);direct=views[1,goal]+.2*r.normal(size=x.shape)
    dest=roll(x,wb,4);sa=signature(y,wa)
    sb=np.concatenate([signature(z.reshape(-1,48),wb).reshape(len(z),len(paths),-1) for z in np.array_split(dest,16)])
    wrong=[tests.index(tuple(2-k for k in p)) for p in tests]
    codea=ca.code(y);codeb=cb.code(x);cs=graph_paths(codeb,cb.edges)
    ideal=graph_signature(edges)
    cosine=lambda t:np.einsum('npi,ni->np',norm(dest),norm(t)).argmax(1)
    idx=np.stack([match(sb,sa),match(sb[:,:,:3],sa[:,:3]),match(rates(sb),rates(sa)),match(sb,sa[:,wrong]),
                  cosine(y),cosine(direct),match(cb.sig[cs],ca.sig[codea]),match(ideal[ids],ideal[goal])],1)
    end=np.take_along_axis(ids,idx,axis=1)
    success=end==goal[:,None];score=success.mean(0)
    tests_ok=[score[0]>=.75,score[0]>=score[7]-.10,*[score[0]>=score[j]+.25 for j in (4,1,2,3)]]
    ex=[]
    for i in sorted(set([0,len(goal)//2,len(goal)-1,*np.where(~success[:,0])[0][:1]])):
        ex.append(dict(i=i,x=x[i],goal=y[i],direct=direct[i],a=sa[i],b=sb[i,idx[i,0]],countA=ca.sig[codea[i]],countB=cb.sig[cs[i,idx[i,6]]],
            predictions=dest[i,idx[i]],truth=views[1,end[i]],steps=[dict(x=walks[j][0][0],button=walks[j][1][0],
            forecast=walks[j][0][0]@[wa,wb][j][walks[j][1][0]],target=walks[j][0][1]) for j in range(2)]))
    err=[np.mean((np.einsum('ni,nij->nj',u[:-1],w[a])-u[1:])**2) for (u,a),w in zip(walks,[wa,wb])]
    return dict(seed=seed,edges=edges,weights=[wa,wb],counts=[ca.n,cb.n],start=start,goal=goal,idx=idx,end=end,score=score,err=err,
        unique=len(np.unique(ideal,axis=0)),chance=(ids==goal[:,None]).mean(),examples=ex,checks=tests_ok,passes=all(tests_ok),viable=min(score[7],score[5])>=.8,tie=abs(score[0]-score[6])<=.05)
if __name__=='__main__':
    out=[run(seed) for seed in range(45600,45620)]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
