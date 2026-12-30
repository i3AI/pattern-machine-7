from run import *
from itertools import combinations
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
first=[]
for r,b in zip(R,json.loads((here.parent/'444/results.json').read_text())):
    l=np.array(r['log']);assert r['delta']<1e-9
    assert np.array_equal(l[:,:11],np.array(b['log'])[:,:11])
    for k,j in enumerate((11,16)):
        admit=np.flatnonzero(l[:,j+3])
        assert np.array_equal(np.minimum(6,l[:,j+3].cumsum()),l[:,j+2])
        assert np.array_equal(admit[6:]+1,[e[0] for e in r['events'][k]])
        assert np.all(np.diff(admit)>=10)
        for t,i,d,c in r['events'][k]:assert ((0<=i<d<6 and c>=0) if k else (d==0 and i==-1))
    assert np.array_equal(l[:,20],l[:,19].cumsum()*512)
    visits=[l[l[:,0]==i] for i in range(12)]
    cols=[4,5,6,7,8,9,10,11,12,16,17]
    late=np.stack([np.mean([v[-8:,cols].mean(0) for v in visits if v[0,1]==j],0) for j in range(3)])
    early=np.mean([v[1:4,cols].mean(0) for v in visits[3:]],0)
    first.extend(v[0,cols] for v in visits[3:])
    assert np.allclose(early,r['early']) and np.allclose(late,r['late'])
    for k,(j,name) in enumerate([(7,'oldest'),(9,'pool')]):
        tests=[*((late[:,j]-.02)/1.3<=late[:,3]),(early[j]-.02)/1.5<=early[3],early[j]/early[0]<=.8,early[j]/early[1]<=.8]
        assert tests==r['tests'][k] and all(tests)==r[name]
    assert r['gain']==(early[9]/early[7]<=.8) and r['viable']==all(late[:,3]<.40)
    for e in r['examples']:
        for m in e['models']:
            assert m['x']==e['prior']['x'] and m['target']==e['prior']['target']
            assert np.allclose(np.array(m['x'])@m['matrix'],m['pred'])
            assert np.allclose(np.einsum('i,ijk->jk',m['weights'],m['stored']),m['matrix'])
    # Reconstruct each original candidate on its raw training features for the first merge.
    hist=[]
    for i,j,k,n,x,y,a,d,z,law in prev.world(r['seed']):
        hist.append((prev.design(a,d),z.ravel()))
        if len(hist)==admit[5]:break
    sets=[]
    for t in admit[:6]:
        h,z=map(np.vstack,zip(*hist[t-9:t-1]))
        w=np.linalg.solve(h.T@h+.512*np.eye(192),h.T@z.ravel())
        sets.append((h,z.ravel(),w))
    def cost(i,j):
        x,y,_=zip(sets[i],sets[j]);h=np.vstack(x)
        w=np.linalg.solve(h.T@h+1.024*np.eye(192),h.T@np.hstack(y))
        return sum(np.linalg.norm(u@(w-v))**2 for u,_,v in [sets[i],sets[j]]),i,j
    c,i,j=min(cost(i,j) for i,j in combinations(range(6),2))
    assert np.allclose([i,j,c],r['events'][1][0][1:])
    print(r['seed'],np.where(np.logical_not(r['tests'][0]))[0],np.where(np.logical_not(r['tests'][1]))[0],r['gain'],early[[7,9]].round(4))
for k in ('oldest','pool','gain','viable','tests'):print(k,np.sum([r[k] for r in R],0))
for k in ('early','late'):
    z=np.array([r[k] for r in R]);print(k,z.mean(0).round(5),z.std(0).round(5))
print('first',np.mean(first,0).round(5),'events',np.mean([[len(v) for v in r['events']] for r in R],0))
