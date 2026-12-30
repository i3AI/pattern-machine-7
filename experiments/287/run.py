from pathlib import Path
import numpy as np,json,runpy,itertools
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'286/run.py'))
def learn(a,z):
    loops=set()
    for n in (2,4):
        key=np.lib.stride_tricks.sliding_window_view(a,n)@(4**np.arange(n-1,-1,-1))
        cnt=np.bincount(key,minlength=4**n);bad=np.bincount(key[z[:-n]!=z[n:]],minlength=4**n)
        loops.update(np.base_repr(int(i),base=4).zfill(n) for i in np.where((cnt>=8)&(bad==0))[0])
    words=[''.join(s) for s in itertools.product('0123',repeat=2)]
    inv={c:next((d for d in '0123' if c+d in loops),'?') for c in '0123'}
    erase={s:'' for s in words if s in loops}
    rules=dict(erase)
    for s in words:
        if s not in rules:
            for t in words:
                if t>=s:break
                if s+inv[t[1]]+inv[t[0]] in loops:rules[s]=t;break
    return erase,rules
def addresses(a,rules):
    state='';ids={};g=[];cost=0;length=0;examples=[]
    for i,c in enumerate(a):
        g.append(ids.setdefault(state,len(ids)));length+=len(state)
        j=max(0,len(state)-1);state+=str(c)
        while j+1<len(state):
            pair=state[j:j+2]
            if pair in rules:
                state=state[:j]+rules[pair]+state[j+2:];j=max(0,j-1);cost+=1
            else:j+=1
        if i<8:examples.append(state)
    return np.array(g),cost,length/len(a),examples
def count(x):
    n=np.unique(x,return_counts=True)[1];return n@(n-1)//2
def run(seed,mode):
    rng=np.random.default_rng(seed);perm=rng.permutation(4)
    def stream(n):
        a=rng.integers(4,size=n);x=base['physical'](a,rng.integers(256),mode,perm)
        return a,x,rng.integers(2,size=256)[x]
    train,u,z=stream(16384)
    tile=rng.integers(2,size=16)[(u//16%4)*4+u%4]
    a,x,v=stream(8192);y=v[1:];b=len(y)//2;ix=b+np.arange(6)*512
    def update(p,k):
        ranks=base['base']['base']['ranks']
        return np.where(k>=0,(ranks(2*k+y)+4*p)/(ranks(k)+4),p)
    p=update(np.full(len(y),.5),a);raw=np.zeros(len(a),int)
    for j in range(3):
        raw[j:]+=(v[:-1]*4+a)[:len(a)-j]<<(3*j)
        c=raw.copy();c[:j]=-1;p=update(p,c)
    def measure(q):return dict(loss=-np.log2(q[b:]).mean(),pred=q[ix])
    def location(g):
        joint=count(g[b:]*256+x[b:-1])
        return dict(**measure(update(p,g*4+a)),precision=joint/max(1,count(g[b:])),recall=joint/count(x[b:-1]),states=len(set(g)),address=g[ix])
    def end(k,i):return base['physical'](np.array(list(map(int,k)),int),i,mode,perm)[-1]
    def evaluate(obs):
        erase,rules=learn(train,obs)
        models=dict(raw=measure(p),place=location(x[:-1]))
        for name,d in [('cancel',erase),('rewrite',rules)]:
            g,c,l,e=addresses(a,d)
            bad={s:t for s,t in d.items() if any(end(s,i)!=end(t,i) for i in range(256))}
            models[name]=dict(**location(g),rules=d,bad=bad,cost=c,length=l,examples=e)
        r=models['rewrite']
        return dict(models=models,false=bool(r['bad']),win=not r['bad'] and r['precision']>=.99 and r['recall']>=.25 and all(models[k]['loss']-r['loss']>=.05 for k in ['cancel','raw']))
    return dict(random=evaluate(z),tile=evaluate(tile),prefix=a[:8],views=[v[i-2:i+1] for i in ix],actions=[a[i-2:i+1] for i in ix],target=y[ix])
if __name__=='__main__':
    rows=[dict(seed=i,ordinary=run(i,0),flip=run(i,2),both=run(i,3)) for i in range(28700,28720)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
