"""Exploratory accounting for the same 20 devices. No extra model selection."""
from run import *
rows=json.loads((here/'results.json').read_text())
for r in rows:
    rng=np.random.default_rng(r['seed']);M,_,_=base['world'](rng)
    sensor=(M==np.arange(256)[:,None])@(1<<np.arange(4))
    N=131072;A=rng.integers(4,size=N+65536);x=np.empty(N+1,int);x[0]=rng.integers(256)
    for i,c in enumerate(A[:N]):x[i+1]=M[x[i],c]
    z=sensor[x];a=A[:N];t=get(z,a);f,_=fit(t[:-1],a[1:],z[2:],16)
    u=np.arange(256*64);q=u//64;R=(u[:,None]>>np.array([4,2,0]))&3;S=[sensor[q]]
    for c in R.T:q=M[q,c];S.append(sensor[q])
    first=f(key(S[0],R[:,0],S[1]));second=f(key(S[1],R[:,1],S[2]))
    assert first.min()>=0 and second.min()>=0
    loss=entropy(key(first,R[:,1],second),R[:,2],S[3])[0]
    m=r['models'];assert abs(entropy(second,R[:,2],S[3])[0]-m['first']['risk'])<1e-10
    r['lower']=loss-m['three']['risk'];r['upper']=m['repeat']['risk']-loss
    assert min(r['lower'],r['upper'])>-1e-10
for k in ['lower','upper']:print(k,np.mean([r[k] for r in rows]),np.std([r[k] for r in rows],ddof=1))
print('Upper larger',sum(r['upper']>r['lower'] for r in rows))
for k in ['three','direct']:
    a=[r['models'][k]['loss']-r['models']['repeat']['loss'] for r in rows]
    print(k,np.mean(a),np.std(a,ddof=1),sum(d>0 for d in a))
