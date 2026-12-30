from pathlib import Path
import numpy as np,json,runpy,math
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'146/run.py'))
freq,models,merge,equiv=[alg[k] for k in ('freq','models','merge','equiv')]
half=np.array([math.lgamma(.5+i)-math.lgamma(.5) for i in range(4097)])/np.log(2)
allprior=np.array([math.lgamma(6+i)-math.lgamma(6) for i in range(4097)])/np.log(2)
def code(C,k,m):
    cost=24*np.log2(k)+k*k*np.log2(m)
    n=C.sum(1);fit=(C*np.log2(np.maximum(n[:,None],1)/np.maximum(C,1))).sum()
    return cost+allprior[n.astype(int)].sum()-half[C.astype(int)].sum(),cost,fit
def reduce(g,u):
    k=g.max()+1;H=u.reshape(k,k);sig=np.column_stack([H,H.T])
    _,idx,v=np.unique(sig,axis=0,return_index=True,return_inverse=True)
    return v.reshape(-1)[g],H[np.ix_(idx,idx)].ravel()
def world(seed,name):
    r=np.random.default_rng([seed,dict(threshold=0,maximum=1,rare=2)[name]])
    if name=='rare':
        k,m=3,3;t=r.permutation([0]*12+[1]*10+[2]*2)
    else:
        k,m=(4,2) if name=='threshold' else (3,3)
        t=r.permutation(np.arange(24)%k)
    side=np.zeros(24,int)
    for i in range(k):side[np.where(t==i)[0][::2]]=1
    allowed=np.flatnonzero((side[:,None]==side).ravel());test=np.setdiff1d(np.arange(576),allowed)
    x,y=np.indices((k,k));rule=dict(threshold=(x+y>=4).astype(int),maximum=np.maximum(x,y),rare=np.where((x==1)|(y==1),1,2*((x==2)&(y==2))))[name]
    labels=rule[t[:,None],t].ravel();lamps=r.permutation(12)[:m]
    truth=np.eye(12)[lamps[labels]]*.85+.15/12
    inputs=r.choice(allowed,4096);Y=np.where(r.random(4096)<.85,lamps[labels[inputs]],r.integers(12,size=4096))
    if name=='rare':
        test=test[np.argsort(labels[test]!=2,kind='stable')];assert sum(labels[test]==2)==2
    C=np.zeros((24,24,12));scores={};out=dict(k=k,m=m,classes=t,lamps=lamps,rule=rule,test=test[:24],truth=truth[test[:24]])
    for i in range(0,4096,128):
        ix=inputs[i:i+128];z=Y[i:i+128]
        if i:
            M=models(C)
            for key,(P,g,u,rows) in M.items():
                if key[1]:scores[key]=scores.get(key,0)-np.log2(P[rows[ix],z]).sum()
        np.add.at(C,(ix//24,ix%24,z),1)
        if i+128 not in (512,4096):continue
        M=models(C);A=C.reshape(-1,12)
        costs={key:code(merge(A,M[key][3]),*key) for key in scores}
        def pick(j):return min(costs,key=lambda x:(costs[x][j],x))
        selected=min(scores,key=lambda x:(scores[x],x))
        choices={label:M[key][1:3] for label,key in dict(cumulative=selected,likelihood=pick(2),code=pick(0),known=(k,m)).items()}
        choices['exact']=reduce(*choices['cumulative']);choices['true']=(t,rule.ravel())
        d={}
        for key,(g,u) in choices.items():
            j=int(g.max()+1);l=int(u.max()+1);rows=u[(g[:,None]*j+g).ravel()]
            H=merge(A,rows);p=freq(H)[rows[test]];tv=abs(p-truth[test]).sum(1)/2
            total,storage,fit=code(H,j,l)
            d[key]=dict(k=j,m=l,g=g,u=u,correct=equiv(g,t) and equiv(rows,labels),tv=tv.mean(),rare=tv[:2].tolist() if name=='rare' else None,outputs=p[:24],total=total,storage=storage,fit=fit)
        assert np.array_equal(d['cumulative']['outputs'],d['exact']['outputs'])
        out[str(i+128)]=dict(models=d,available=any(equiv(t,M[key][1]) and equiv(labels,M[key][3]) for key in costs),exposures=int((labels[inputs[:i+128]]==2).sum()) if name=='rare' else None)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,**{n:world(i,n) for n in ['threshold','maximum','rare']}) for i in range(4900,4920)],default=lambda a:a.tolist()))
