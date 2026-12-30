from pathlib import Path
import numpy as np,runpy,json,heapq
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'280/run.py'));counts=base['counts'];merge=base['merge']
def graph(A):return [{int(i):1 for i in np.flatnonzero(row) if i!=j} for j,row in enumerate(A)]
def search(edges,s,t=None,group=None):
    dist={s:0};parent={};q=[(0,s)];work=0
    while q:
        d,v=heapq.heappop(q)
        if d!=dist[v]:continue
        if v==t:break
        for w,c in edges(v).items():
            work+=1
            if group is not None and group[v]!=group[w]:continue
            if d+c<dist.get(w,10**9):
                dist[w]=d+c;parent[w]=v;heapq.heappush(q,(d+c,w))
    return dist,parent,work
def path(p,s,t):
    a=[t]
    while a[-1]!=s:a.append(p[a[-1]])
    return a[::-1]
def summarize(A,g):
    B=[{} for _ in A];parents={};work=0
    for v,row in enumerate(A):
        for w,c in row.items():
            work+=1
            if g[v]!=g[w]:B[v][w]=c
    ports=set(i for i,b in enumerate(B) if b)
    for v in sorted(ports):
        d,p,c=search(A.__getitem__,v,group=g);work+=c;parents[v]=p
        for w,l in d.items():
            if w!=v and w in ports:B[v][w]=l
    return dict(B=B,g=g,parents=parents,cost=work,ports=len(ports),edges=sum(map(len,B)),pointers=sum(map(len,parents.values())))
def route(A,layers,s,t):
    def level(v):
        for j,l in enumerate(layers):
            g=l['g']
            if g[v]==g[s] or g[v]==g[t]:return j
        return len(layers)
    def edges(v):
        j=level(v)
        return layers[j-1]['B'][v] if j else A[v]
    d,p,c=search(edges,s,t)
    def expand(v,w,j):
        if not j:return [w]
        l=layers[j-1]
        a=path(l['parents'][v],v,w) if l['g'][v]==l['g'][w] else [v,w]
        return [z for x,y in zip(a,a[1:]) for z in expand(x,y,j-1)]
    a=path(p,s,t);b=[s]
    for v,w in zip(a,a[1:]):b+=expand(v,w,level(v))
    assert len(b)-1==d[t]
    return b,c
def two(A,s,t):
    F=[[s],[t]];D=[{s:0},{t:0}];P=[{},{}];work=0;j=0
    while F[j]:
        N=[]
        for v in F[j]:
            for w in A[v]:
                work+=1
                if w not in D[j]:
                    D[j][w]=D[j][v]+1;P[j][w]=v;N.append(w)
        meet=[w for w in N if w in D[1-j]]
        if meet:
            z=min(meet,key=lambda w:D[0][w]+D[1][w])
            return path(P[0],s,z)+path(P[1],t,z)[-2::-1],work
        F[j]=N;j=1-j
def run(seed):
    rng=np.random.default_rng(seed);M,names,walls=base['world'](rng)
    N=131072;x=np.empty(N+1,int);x[0]=rng.integers(256)
    # Match 280 draws including the unused tail.
    for i,a in enumerate(rng.integers(4,size=N+65536)[:N]):x[i+1]=M[x[i],a]
    C=counts(x[:N],x[1:],256,256);A=graph(C+C.T)
    real=graph(counts(np.repeat(np.arange(256),4),M.flatten(),256,256))
    F=merge(C);a=F[x];V=max(F)+1
    G=merge(counts(a[:-1],a[1:],V,V))[F]
    L=summarize(A,F);H=summarize(A,G);U=summarize(L['B'],G)
    tables=[search(A.__getitem__,s) for s in range(256)]
    truth=[search(real.__getitem__,s)[0] for s in range(256)]
    assert all(len(d)==256 for d,p,w in tables)
    plans=dict(repeat=[L,U],first=[L],large=[H],raw=[],meet=[],all=[])
    rng=np.random.default_rng([seed,282]);samples=[];ok=[];costs={k:[] for k in plans}
    for i in range(256):
        s,t=map(int,rng.choice(256,2,replace=False));d,p,_=tables[s]
        examples={};ok.append(d[t]==truth[s][t])
        for k,layers in plans.items():
            if k=='all':b,c=path(p,s,t),1
            elif k=='meet':b,c=two(A,s,t)
            else:b,c=route(A,layers,s,t)
            assert b[0]==s and b[-1]==t and len(b)-1==d[t] and all(w in real[v] and w in A[v] for v,w in zip(b,b[1:]))
            costs[k].append(c);examples[k]=dict(route=b,work=c)
        if i<8:samples.append(dict(s=s,t=t,actual=truth[s][t],models=examples))
    models={}
    for k,layers in plans.items():
        setup=sum(e[2] for e in tables) if k=='all' else sum(l['cost'] for l in layers)
        models[k]=dict(setup=setup,query=sum(costs[k]),total=setup+sum(costs[k]),extra=65536 if k=='all' else sum(l['edges'] for l in layers),pointers=65280 if k=='all' else sum(l['pointers'] for l in layers))
    return dict(seed=seed,names=names,walls=walls,first=F,large=G,models=models,samples=samples,optimal=np.mean(ok),edges=sum(map(len,A)),levels=[{k:l[k] for k in ['ports','edges','pointers','cost']} for l in [L,U,H]],win=np.mean(ok)>=.99 and all(models['repeat']['total']<=.8*models[k]['total'] for k in ['first','large','raw','meet']))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(28200,28220)],default=lambda x:x.tolist(),allow_nan=False))
