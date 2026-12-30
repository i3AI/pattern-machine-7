from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'278/run.py'))
def device(seed):
    return base['base']['device'](np.random.default_rng([seed,4]),4)[1]
def selected(P):
    g=base['full'](P)
    xs=[1]
    for x in xs:
        for y in P[x]:
            if y not in xs:xs.append(y)
    return any(g[x]==g[y] and (x^y)&2 for x in xs for y in xs)
def walk(B,s,z=0):
    for c in s:z=B[z,int(c)]
    return z
def verify(P,B,Y,lamps):
    seen={(1,0)};queue=[(1,0,'')]
    for count,(x,z,s) in enumerate(queue,1):
        for j in lamps:
            if (x>>j)&1!=Y[z,j]:return (s,j),count
        for i in range(3):
            pair=P[x,i],B[z,i]
            if pair not in seen:seen.add(pair);queue.append((*pair,s+str(i)))
    return None,len(queue)
def learn(P,k,cache,old=None):
    initial=len(cache);lamps={'old':[0],'separate':[1]}.get(k,[0,1])
    reps=[''];deck=[('',j) for j in lamps]
    if k in ['repair','frozen']:reps=old['reps'].copy();deck=old['deck'].copy()
    def ask(s,j):
        if (s,j) not in cache:cache[s,j]=int(walk(P,s,1)>>j&1)
        return cache[s,j]
    def vec(s):return tuple(ask(s+d,j) for d,j in deck)
    trace=[];visits=0;calls=0
    for it in range(33):
        ids={vec(s):i for i,s in enumerate(reps)}
        assert len(ids)==len(reps)
        rows=[]
        for s in reps:
            row=[]
            for c in '012':
                v=vec(s+c)
                if v not in ids:ids[v]=len(ids);reps.append(s+c)
                row.append(ids[v])
            rows.append(row)
        B=np.array(rows);Y=np.full((len(B),2),-1)
        for i,s in enumerate(reps):
            for j in lamps:Y[i,j]=ask(s,j)
        if k=='frozen':break
        bad,v=verify(P,B,Y,lamps);visits+=v;calls+=1
        if bad is None or it==32:break
        s,j=bad
        truth=ask(s,j);z=[0]
        for c in s:z.append(B[z[-1],int(c)])
        a=0;b=len(s)
        while b-a>1:
            m=(a+b)//2
            if ask(reps[z[m]]+s[m:],j)==truth:a=m
            else:b=m
        left=reps[z[a]]+s[a];right=reps[z[b]];d=s[b:]
        assert vec(left)==vec(right) and ask(left+d,j)!=ask(right+d,j)
        trace.append(dict(path=s,lamp=j,left=left,right=right,ending=d,truth=truth,pred=Y[z[-1],j]))
        deck.append((d,j))
    return dict(reps=reps,deck=deck,B=B,Y=Y,trace=trace,reads=len(cache)-initial,new=sum(j for s,j in cache),calls=calls,visits=visits,entries=(3+len(lamps))*len(B))
def run(seed):
    P=device(seed);cache={};old=learn(P,'old',cache)
    assert verify(P,old['B'],old['Y'],[0])[0] is None
    models={k:learn(P,k,cache.copy(),old) for k in ['frozen','repair','joint','separate']}
    paths=['','0','1','2','012012','120102201220']
    for k,m in models.items():
        if k=='separate':m['entries']+=old['entries']
        m['bad']=[]
        for j in range(2):
            t=old if k=='separate' and j==0 else m
            bad=verify(P,t['B'],t['Y'],[j])[0]
            m['bad'].append(bad)
            if bad and bad[0] not in paths:paths.append(bad[0])
        m['exact']=not any(m['bad'])
    assert selected(P)==(not models['frozen']['exact'])
    for k,m in models.items():
        def output(s,j):
            t=old if k=='separate' and j==0 else m
            return t['Y'][walk(t['B'],s),j]
        m['pred']=[[output(s,j) for j in range(2)] for s in paths]
    return dict(seed=seed,paths=paths,actual=[[int(walk(P,s,1)>>j&1) for j in range(2)] for s in paths],old=old,models=models)
if __name__=='__main__':
    seeds=list(range(17900,17920));i=18000
    while len(seeds)<40:
        if selected(device(i)):seeds.append(i)
        i+=1
    rows=[run(s) for s in seeds]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
