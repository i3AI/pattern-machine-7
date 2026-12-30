from pathlib import Path
import numpy as np,itertools,runpy,json
here=Path(__file__).resolve().parent
C=runpy.run_path(str(here.parent/'274/run.py'))['combine']
tiles=[(i,) for i in range(3)];contexts=[()]+tiles
def train(s,mode):
    seen={};names={};reps=[];calls=0;deck=list(itertools.product(contexts if mode=='both' else [()],contexts))
    def phys(seq):
        x=9
        for k in seq:x=C[x,s[k]]
        return int(x)
    def label(seq):
        nonlocal calls
        calls+=1
        if seq not in seen:seen[seq]=phys(seq)&1
        return seen[seq]
    def add(x):
        sig=tuple(label(l+x+r) for l,r in deck)
        if sig not in names:names[sig]=len(reps);reps.append(x)
        return names[sig]
    add(())
    prim=[add(x) for x in tiles] if mode!='prefix' else None
    sizes=[len(reps)];rows={}
    while True:
        n=len(reps)
        if n>128:raise ValueError('overflow')
        for i,j in itertools.product(range(n),range(3 if mode=='prefix' else n)):
            if (i,j) not in rows:rows[i,j]=add(reps[i]+(tiles[j] if mode=='prefix' else reps[j]))
        sizes.append(len(reps))
        if len(reps)==n:break
    tab=np.array([[rows[i,j] for j in range(3 if mode=='prefix' else n)] for i in range(n)])
    values=np.array([phys(x) for x in reps]);targets=np.array([v[0] for v in names])
    out=dict(probes=len(seen),requests=calls,sizes=sizes,reps=reps,sigs=list(names),tab=tab,prim=prim,values=values)
    if prim is not None:
        i,j,k=np.indices((n,n,n))
        out.update(closed=bool(np.array_equal(values[tab],C[values[:,None],values]) and np.array_equal(values[prim],s)),assoc=bool(np.array_equal(tab[tab[i,j],k],tab[i,tab[j,k]])))
    return out,targets
def trans(tab,s):
    states=[tuple(range(len(tab)))];codes={states[0]:0};values=[9]
    for i,u in enumerate(states):
        for a in range(3):
            v=tuple(tab[list(u),a])
            if v not in codes:
                codes[v]=len(states);states.append(v);values.append(C[values[i],s[a]])
            else:assert values[codes[v]]==C[values[i],s[a]]
    return len(states)
def run(seed):
    rng=np.random.default_rng(seed);s=rng.permutation([6,11,1]);bank={};end={}
    for k in ['both','right','prefix']:bank[k],end[k]=train(s,k)
    tab=bank['prefix']['tab'];nt=trans(tab,s)
    def evaluate(x):
        n=len(x);v=np.full(n,9);p=np.zeros(n,int)
        for col in x.T:v=C[v,s[col]];p=tab[p,col]
        y=v&1;pred=dict(prefix=end['prefix'][p],given=y)
        def reduce(z,fun):
            while z.shape[1]>1:
                m=z.shape[1]//2*2;q=fun(z[:,:m:2],z[:,1:m:2])
                z=np.concatenate([q,z[:,m:]],axis=1)
            return z[:,0]
        q=reduce(tab.T[x],lambda a,b:np.take_along_axis(b,a,axis=2))
        pred['transform']=end['prefix'][q[:,0]]
        for k in ['both','right']:
            t=bank[k]['tab'];z=np.array(bank[k]['prim'])[x]
            u=z[:,0]
            for col in z.T[1:]:u=t[u,col]
            pred[k+'Left']=end[k][u];pred[k+'Balanced']=end[k][reduce(z,lambda a,b:t[a,b])]
        return dict(n=n,rate=y.mean(),errors={k:int(np.sum(u!=y)) for k,u in pred.items()},x=x[:4],truth=y[:4],examples={k:v[:4] for k,v in pred.items()})
    short=[evaluate(np.array(list(itertools.product(range(3),repeat=h)))) for h in range(1,9)]
    counts=[np.arange(16)%2]
    for _ in range(32):counts.append(counts[-1][C[:,s]].sum(1))
    v=np.full(1024,9);xs=[]
    for j in reversed(range(32)):
        choices=C[v[:,None],s];weights=counts[j][choices];cum=weights.cumsum(1)
        i=(rng.random((1024,1))*cum[:,-1:]>=cum).sum(1);xs.append(i);v=choices[np.arange(1024),i]
    tests=short+[evaluate(rng.integers(3,size=(4096,32))),evaluate(np.array(xs).T)]
    assert tests[-1]['rate']==1 and all(x['sigs'][0][0]==1 for x in bank.values())
    errors={k:sum(t['errors'][k] for t in tests) for k in tests[0]['errors']}
    return dict(seed=seed,s=s,bank=bank,tests=tests,errors=errors,transforms=nt,prob=float(counts[-1][9]/3**32),passed=bool(bank['both']['closed'] and not bank['right']['closed'] and len(bank['both']['reps'])>4 and not errors['bothLeft'] and not errors['bothBalanced']),shortcut=bool(not errors['prefix'] and not errors['transform']))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(17600,17620)],default=lambda x:x.tolist(),allow_nan=False))
