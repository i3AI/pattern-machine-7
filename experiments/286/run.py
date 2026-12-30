from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'285/run.py'))
count=base['count']
def trace(a,k):
    X=(a<2).astype(int);Y=1-X
    dx=X*(1-2*(a%2));dy=Y*(1-2*(a%2))
    if k&1:dx*=1-2*(Y.cumsum()%2)
    if k&2:dy*=1-2*(X.cumsum()%2)
    return np.r_[0,(dx.cumsum()%16)*16+dy.cumsum()%16]
def physical(a,start,mode,perm):
    x,y=divmod(int(start),16);result=[start]
    for c in perm[a]:
        d=1-2*int(c%2)
        if c<2:x=(x+(-d if mode&1 and y%2 else d))%16
        else:y=(y+(-d if mode&2 and x%2 else d))%16
        result.append(16*x+y)
    return np.array(result)
def run(seed,mode):
    rng=np.random.default_rng(seed);swap=int(rng.integers(2))
    perm=np.arange(4)^(2*swap)^np.repeat(rng.integers(2,size=2),2)
    actual=3-mode if swap and mode in (1,2) else mode
    def stream(L):
        a=rng.integers(4,size=L);x=physical(a,rng.integers(256),mode,perm)
        z=rng.integers(2,size=256)[x];g=trace(a,actual)
        assert len(set(zip(x,g)))==len(set(x))==len(set(g))
        return a,x,z
    a,x,z=stream(1024);axis=a//2
    alt=np.all(np.diff(np.lib.stride_tricks.sliding_window_view(axis,4),axis=1)!=0,axis=1)
    local=[];glob=[];tests=[]
    for k in range(4):
        g=trace(a,k)
        hit=alt&(g[4:]==g[:-4]);tests.append(hit.sum())
        local.append((z[4:][hit]!=z[:-4][hit]).mean() if hit.any() else 1.)
        glob.append(np.bincount(g*2+z,minlength=512).reshape(-1,2).min(1).sum())
    rules=dict(local=np.argmin(local),globalFit=np.argmin(glob),fixed=0)
    a,x,z=stream(16384);b=8192;y=z[1:];ids=b+np.arange(6)*1024
    p=np.full(len(y),.5)
    def update(p,keys):
        n=base['base']['ranks'](keys);h=base['base']['ranks'](2*keys+y)
        return np.where(keys>=0,(h+4*p)/(n+4),p)
    p=update(p,a);keys=np.zeros(len(a),int)
    for j in range(3):
        keys[j:]+=(z[:-1]*4+a)[:len(a)-j]<<(3*j)
        c=keys.copy();c[:j]=-1;p=update(p,c)
    def measure(q):return dict(loss=-np.log2(q[b:]).mean(),pred=q[ids])
    models=dict(recent=measure(p))
    for k,g in dict(**{k:trace(a,v)[:-1] for k,v in rules.items()},place=x[:-1]).items():
        q=update(p,g*4+a);pairs=count(g[b:]*256+x[b:-1])
        models[k]=dict(**measure(q),states=len(set(g)),precision=pairs/count(g[b:]),recall=pairs/count(x[b:-1]),address=g[ids])
    for k,v in rules.items():
        m=models[k]
        m['passTest']=v==actual and min(m['precision'],m['recall'])>=.99 and m['loss']<=models['place']['loss']+.01
        m['gain']=models['fixed']['loss']-m['loss']>=.25
    return dict(actual=actual,local=local,tests=tests,glob=glob,rules=rules,models=models,views=[z[t-2:t+1] for t in ids],actions=[a[t-2:t+1] for t in ids],target=y[ids])
if __name__=='__main__':
    rows=[dict(seed=i,ordinary=run(i,0),flip=run(i,2),both=run(i,3)) for i in range(28600,28620)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
