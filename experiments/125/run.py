import numpy as np,json
from pathlib import Path
import runpy
here=Path(__file__).resolve().parent
Unit=runpy.run_path(str(here.parent/'122/run.py'))['Unit']
alg=runpy.run_path(str(here.parent/'123/run.py'))
groups,pool,prob=[alg[k] for k in ('groups','pool','prob')]
def split(S,N):
    g=groups(S,N)
    return prob(pool(S,g,g))[g[:,None],g],g
def pair(x,w):
    mask=(1<<w)-1
    return (x>>w)&mask,x&mask
def walk(r,w):
    n=1<<w;m=n*n//2
    while True:
        block=r.permutation(n);edges=[[] for _ in range(m)];back=[[] for _ in range(m)]
        for x in range(2*m):
            a,b=pair(x,w)
            if block[a]!=b:
                edges[x>>1].append(x%m);back[x%m].append(x>>1)
        def connected(graph):
            seen={0};q=[0]
            for v in q:
                for u in graph[v]:
                    if u not in seen:seen.add(u);q.append(u)
            return len(q)==m
        if connected(edges) and connected(back):break
    state=int(r.integers(m));seq=[]
    for _ in range(520):
        state=int(r.choice(edges[state]));seq.append(state%2)
    return np.array(seq),block
def world(seed,w):
    r=np.random.default_rng([seed,w]);t=r.permutation([0,0,1,1]);n=1<<w
    while True:
        f=r.permutation([0,1]*(n//2))
        if all((f!=f[np.arange(n)^(1<<k)]).any() for k in range(w)):break
    bits,block=walk(r,w);alias=np.array([np.where(t==k)[0] for k in range(2)])
    keys=alias[bits,r.integers(2,size=len(bits))]
    x=np.arange(256);a,b=pair(x,w);test=np.repeat(x[block[a]==b],4)
    weights=2**np.arange(7,-1,-1)
    trials=alias[((test[:,None]&weights)>0).astype(int),r.integers(2,size=(len(test),8))]
    a,b=pair(test,w);truth=f[a]^f[b]
    S,N=np.zeros((2,4,4));g=np.zeros(4,int);obs=0;real=0;loss=np.zeros(2)
    tables={k:np.zeros((2,1<<k,1<<k)) for k in (3,4)}
    T,U=np.zeros((2,n,n));flat=Unit(8);checks=[];live=[];trace=[];chosen=[]
    def predict(h,z):
        ps={};labels={}
        for k,(A,B) in tables.items():
            p,c=split(A,B);ij=pair(h,k);ps[str(k)]=p[ij];labels[str(k)]=c
            if k==w:ps['counts']=prob(A[ij])
        ps['informed']=ps[str(w)];ps['select']=ps[str(3+loss.argmin())];ps['flat']=flat.predict(h)[0]
        p,labels['given']=split(T,U);ps['given']=p[pair(z,w)]
        return ps,labels
    for j,u in enumerate(keys):
        obs=(2*obs+g[u])%256;real=(2*real+t[u])%256
        if j>=8:
            a,b=pair(real,w);assert block[a]!=b
            y=f[a]^f[b];val=y^(r.random()<.15)
            ps,_=predict(obs,real);chosen.append(3+int(loss.argmin()))
            live.append([(p-y)**2 for p in ps.values()])
            for k,(A,B) in tables.items():
                p=ps[str(k)];loss[k-3]-=np.log2(.15+.7*(p if val else 1-p))
                ij=pair(obs,k);A[ij]+=2*val-1;B[ij]+=1
            flat.update(obs,val);T[a,b]+=2*val-1;U[a,b]+=1
            trace.append(dict(history=obs,truth=y,reading=val,preds=ps))
        if j:
            v=keys[j-1];d=(t[v]^t[u])^(r.random()<.15);S[v,u]+=2*d-1;N[v,u]+=1
            c=groups(S,N);g=1-c if (c!=g).sum()>2 else c
        if j-7 in (128,512):
            p,c=predict(g[trials]@weights,test)
            checks.append(dict(time=j-7,choice=3+int(loss.argmin()),loss=loss.copy(),code=g,lower=prob(pool(S,g,g))[g[:,None],g],groups=c,models={k:dict(error=((v-truth)**2).mean(),outputs=v) for k,v in p.items()}))
    return dict(classes=t,families=f,trials=trials,truth=truth,trace=trace,chosen=chosen,checks=checks,stream=dict(zip(ps,np.mean(live,0))),final={k:m['error'] for k,m in checks[-1]['models'].items()})
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,three=world(i,3),four=world(i,4)) for i in range(2700,2720)],default=lambda a:a.tolist()))
