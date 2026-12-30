from pathlib import Path
import json,importlib.util
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'075/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
C=m.C;history=m.history;subset=m.subset
L=98304;B=4096
def world(seed,condition):
    rng=np.random.default_rng(seed)
    a=int(rng.integers(8))+8;b=int(rng.integers(4))+4
    y=np.zeros(L,int);p=np.full(L,.5);outer=np.zeros(L,bool);inner=outer.copy()
    x=u=v=0
    for i,r in enumerate(rng.random(L)):
        outer[i]=x+8==a;inner[i]=outer[i] and u+4==b
        if outer[i]:p[i]=.5 if condition=='quiet' else .75
        if inner[i] and condition!='control':p[i]=.9 if v.bit_count()%2 else .1
        z=y[i]=int(r<p[i])
        if inner[i]:v=(v*2+z)%8
        if outer[i]:u=(u*2+z)%4
        x=(x*2+z)%8
    h=history(y)
    assert np.array_equal(subset(h,a),np.where(outer)[0])
    assert np.array_equal(subset(history(y[outer]),b),np.where(inner[outer])[0])
    initial=int(rng.choice(list(C)));order=np.r_[rng.permutation(list(C)),rng.permutation(list(C))][:24]
    keeps={name:initial for name in ['feedback','local','rotate']}
    names=[*keeps,'full','given'];logs={name:[] for name in names}
    examples=[]
    for t in range(24):
        start=t*B;end=start+B
        if t:
            lo=start-B;hh=h[lo:end];s=y[lo:end]
            top=m.search(s,hh,B);paths={}
            for k in C:
                M=subset(hh,k);n=top[k][4];u=s[M];hist=history(u)
                child=m.search(u,hist,n)
                j=max(child,key=lambda r:child[r][0])
                paths[k]=(j,top[k][2]+child[j][0],child,M,hist)
            def predict(k,j):
                _,_,child,M,hist=paths[k]
                q=np.full(B*2,top[k][3])
                if j:
                    q[M]=child[j][3]
                    I=subset(hist,j)
                    q[M[I]]=child[j][1][history(s[M[I]])%8]
                else:q[M]=top[k][1][hist%8]
                return q[B:]
            challenger=int(order[t-1])
            chosen={}
            for name,v in keeps.items():
                pool=[v,challenger]
                if name=='rotate':k=challenger
                elif name=='feedback':k=max(pool,key=lambda r:paths[r][1])
                else:k=max(pool,key=lambda r:top[r][0])
                keeps[name]=k;chosen[name]=(k,paths[k][0],len(set(pool)))
            k=max(C,key=lambda r:paths[r][1]);chosen['full']=(k,paths[k][0],14)
            chosen['given']=(a,b,1)
        else:chosen={name:(0,0,0) for name in names}
        mask=inner[start:end];ids=np.where(mask)[0]
        assert len(ids)
        d=int(ids[0]);tick=start+d
        ex=dict(t=tick,input=y[max(0,tick-192):tick].tolist(),truth=p[tick],actual=int(y[tick]),forecasts={})
        for name,(k,j,cost) in chosen.items():
            z=predict(k,j) if k else np.full(B,.5)
            ex['forecasts'][name]=z[d]
            logs[name].append(dict(path=[k,j],count=cost,error=((z-y[start:end])**2).mean(),
                 distance=((z[mask]-p[start:end][mask])**2).mean(),events=int(mask.sum()),parent=int(k==a),exact=int(k==a and j==b)))
        examples.append(ex)
    result={}
    for name,v in logs.items():
        def avg(rows):
            return {k:float(np.average([r[k] for r in rows],weights=[r['events'] if k=='distance' else 1 for r in rows])) for k in ['error','distance','parent','exact','count']}
        result[name]=dict(early=avg(v[:14]),late=avg(v[14:]),blocks=v)
    return dict(key=[a,b],initial=initial,order=order.tolist(),models=result,examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,**{k:world(i,k) for k in ['visible','quiet','control']}) for i in range(1480,1500)]))
