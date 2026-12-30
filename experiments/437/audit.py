from run import *
from pm7.integrated.r437.memory import pool,Rule
rng=np.random.default_rng(437)
data=[(rng.normal(size=(64+i,9)),rng.normal(size=(64+i,8))) for i in range(28)]
rules=[]
for x,y in data:
    m=Rule(9,8);m.add(x.T@x,x.T@y,len(x));rules.append(m)
i,j,m,c=pool(rules)
def cost(a,b):
    x,y=map(np.vstack,zip(data[a],data[b]))
    w=np.linalg.solve(x.T@x+.001*len(x)*np.eye(9),x.T@y)
    return sum(np.linalg.norm(data[k][0]@(w-rules[k].w))**2 for k in (a,b)),a,b
best=min(cost(a,b) for a in range(28) for b in range(a+1,28))
assert (i,j)==best[1:] and np.isclose(c,best[0])
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
for r,control in zip(R,json.loads((here.parent/'436/results.json').read_text())):
    l=np.array(r['log']);v=l[:,3:].reshape(-1,5,4)
    assert np.array_equal(l[:,:15],control['log']) and r['delta']<1e-10
    assert (v[:,:,3]<=[28,56,28,28,28]).all()
    for k,events in enumerate(r['events']):
        assert events[0][0]==np.flatnonzero(v[:,1,3]>28)[0]+1
        assert np.array_equal(v[:events[0][0],k+3,:3],v[:events[0][0],1,:3])
        for t,i,j,c,m,n in events:
            assert v[t-1,k+3,3]==28 and ((0<=i<j<28 and m==n and c>=0) if k else (i==-1 and j==0 and m>=n))
    for a,(b,y) in enumerate(prev.extension(r['seed'])):
        z=v[l[:,0]==a]
        for key,val in [('first',z[0]),('early',z[1:4].mean(0)),('late',z[-8:].mean(0))]:
            assert np.array_equal(r[key][a],val)
        for e in r['examples'][3*a:3*a+3]:
            assert e['kind']==b and len(e['models'])==5
            for idx,row in enumerate(e['models']):
                assert np.array_equal(row['target'],y[e['t'],0]) and np.allclose(np.array(row['x'])@row['weights'],row['pred'])
                assert row['x']==e['models'][0]['x'] and (idx==2 or row['recent']==e['models'][0]['recent'])
    L,E=[np.array(r[key])[:,:,0] for key in ('late','early')]
    for k,name in enumerate(['oldest','pool']):
        h=k+3
        tests=[len(r['events'][k])>0,*[(z[:,h].mean()-.01)/1.1<=z[:,1].mean() for z in (L[:8],L[10:18])],
               *((L[18:,h]-.005)/1.2<=L[18:,0]),*((E[18:,h]-.005)/1.2<=E[18:,1])]
        assert tests==r['checks'][k] and all(tests)==r[name] and r['recall'][k]==(E[10:18,h].mean()<=.8*E[10:18,2].mean())
        if not all(tests):print(r['seed'],name,np.where(np.logical_not(tests))[0])
for key in ('oldest','pool','recall','checks'):print(key,np.sum([r[key] for r in R],0))
print('events',np.mean([[len(v) for v in r['events']] for r in R],0))
for key,a,b in [('late',0,8),('first',10,18),('early',10,18),('late',10,18),('early',18,19),('early',19,20),('late',18,19),('late',19,20)]:
    z=np.array([r[key] for r in R])[:,a:b].mean(1)
    print(key,a,z.mean(0)[:,0].round(5),z.std(0)[:,0].round(5),'combined',z.mean(0)[:,1].round(5))
