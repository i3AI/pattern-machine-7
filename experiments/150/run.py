import numpy as np,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'149/run.py'))
model,merge,ward,freq,half,whole,X,wt,truth=[alg[k] for k in ('model','merge','ward','freq','half','whole','X','wt','truth')]
def rows(g):
    n=int(g.max()+1);return g[X]@[n*n,n,1]
def rebuild(C,g):
    p=rows(g);H=merge(C,p)
    def fit(u):
        A=merge(H,u);l=len(u)*np.log2(len(A))+whole[A.sum(1).astype(int)].sum()-half[A.astype(int)].sum()
        return l,(g,u,freq(A))
    return min((fit(u) for u in ward(H[:,None,:]).values()),key=lambda v:v[0])
def fixedcost(C,Z):
    g,u,P=Z;M=merge(C,u[rows(g)])
    return -(M*np.log2(P)).sum()
def run(seed,changed):
    r=np.random.default_rng(seed);t=r.permutation(np.arange(16)%4);x=r.integers(16,size=64)
    frames=[x];records=[];C=np.zeros((4096,16));R=C.copy();checks=[];sample=r.choice(4096,12,replace=False)
    worlds={k:truth(t,k) for k in [2,4]}
    uniform=(np.zeros(16,int),np.zeros(1,int),np.full((1,16),1/16));store=[]
    for i in range(240):
        k=4 if 80<=i<176 else 2;g,h,labels,P=worlds[k]
        if changed and i>=176:labels=labels[X[:,::-1]@wt];P=P[X[:,::-1]@wt]
        q=np.stack([np.roll(x,1),x,np.roll(x,-1)],1)@wt
        if i%4==0:
            standard=model(C)[1];fast=model(R)[1]
            fixed=[(fixedcost(R,Z),time,'frozen',Z) for time,Z in [(0,uniform)]+store]
            options=[]
            for time,(v,_,_) in store:
                cost,Z=rebuild(R,v);options.append((cost,time,'refit',Z))
            cost,Z=rebuild(R,fast[0]);options.append((cost+16*np.log2(fast[0].max()+1),i,'fresh',Z))
            choose=lambda a:min(a,key=lambda v:v[0])
            predictors=dict(standard=(0,i,'fresh',standard),fast=(0,i,'fresh',fast),whole=choose(fixed),refit=choose(options),full=choose(fixed+options))
            d=dict(time=i,models={})
            for key,(_,source,how,(v,u,probs)) in predictors.items():
                code=u[rows(v)];dist=probs[code];tv=abs(dist-P).sum(1)/2
                d['models'][key]=dict(tv=tv.mean(),live=tv[q].mean(),source=source,how=how,k=v.max()+1,m=len(probs))
                if i>=168:d['models'][key].update(groups=v,upper=code[sample],outputs=dist[sample])
            if i>=168:d['truth']=P[sample]
            checks.append(d)
            if i and i%32==0:store=(store+[(i,standard)])[-6:]
        y=np.array([np.flatnonzero(g==j) for j in range(k)])[labels[q],r.integers(16//k,size=64)]
        y=np.where(r.random(64)<.15,r.integers(16,size=64),y)
        for A,length in [(C,32),(R,4)]:
            if len(records)>=length:
                a,b=records[-length];np.add.at(A,(a,b),-1)
            np.add.at(A,(q,y),1);assert A.sum()==64*min(i+1,length)
        records=(records+[(q,y)])[-32:];x=y;frames.append(x)
    return dict(types=t,frames=frames,sample=X[sample],checks=checks,early={key:np.mean([v['models'][key]['tv'] for v in checks[45:48]]) for key in predictors})
def pair(seed):
    a,b=run(seed,False),run(seed,True);assert np.array_equal(a['frames'][:177],b['frames'][:177])
    return dict(seed=seed,original=a,changed=b)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([pair(i) for i in range(5200,5220)],default=lambda a:a.tolist()))
