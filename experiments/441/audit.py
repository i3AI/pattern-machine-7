from run import *
from itertools import permutations
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
for row in R:
    seed=row['seed'];r=np.random.default_rng([seed,441])
    laws=[prev.orth(np.random.default_rng([seed,438])),prev.orth(r),prev.orth(r)]
    for law in laws[1:]:visit(r,law,np.eye(8),96)
    t=prev.orth(r);ids=r.permutation(3).tolist()
    assert ids==row['order'] and np.allclose(t,row['sensor'])
    visits=[visit(r,laws[j],t,64) for j in ids[:2]]
    lib=np.array(row['library'])
    for key in ['best','raw']:
        scores=row[key]
        assert sorted(tuple(z[1]) for z in scores)==list(permutations(range(3)))
        assert scores==sorted(scores,key=lambda z:z[0])
        for score,order,u in scores:
            u=np.array(u)
            assert np.allclose(u.T@u,np.eye(8))
            err=[]
            for j,(start,y) in zip(order,visits):
                x,s=describe(start,y,key=='raw')
                pred=(x[48:]@s[47:63]@u.T)@lib[j]@u
                err.append(np.mean((pred-y[48:])**2))
            assert np.isclose(score,np.mean(err))
    start,y=visit(r,laws[ids[-1]],t,17)
    x,s=describe(start,y)
    wrong=prev.orth(r)
    log=np.array(row['log'])
    maps=np.array(row['examples'][0]['maps'])
    assert np.allclose(maps[6],t.T@lib[ids[-1]]@t)
    for h,key in [(0,'best'),(2,'raw')]:
        _,a,u=row[key][0];u=np.array(u)
        assert np.allclose(maps[h],u.T@lib[a[-1]]@u)
    for i in range(1,17):
        if i>1:maps[4]=learn(s[:i])
        pred=(x[i]@s[i-1])@maps
        assert np.allclose(((pred-y[i])**2).mean((1,2)),log[i-1,:8])
        assert np.isclose(np.mean((x[i]@s[i-1]@wrong@maps[0]-y[i]@wrong)**2),log[i-1,-1])
    for e in row['examples']:
        i=e['i']
        assert np.allclose(e['x'],x[i,0]) and np.allclose(e['target'],y[i,0])
        assert np.allclose(np.array(e['x'])@e['s']@np.array(e['maps']),e['outputs'])
        assert np.allclose(np.array(e['bx'])@e['bs']@maps[0],e['broken'])
    a=log[0]
    tests=[row['best'][0][1]==ids,(a[0]-.02)/1.5<=a[6],*[a[0]/a[j]<=.7 for j in (1,5,4,3)]]
    assert tests==row['checks'] and row['passes']==all(tests) and row['viable']==(a[6]<.4) and row['gain']==(a[0]<=.9*a[2])
    print(seed,np.where(np.logical_not(tests))[0],row['gain'],a[[0,2,3,6]].round(3))
for k in ('checks','passes','gain','viable'):print(k,np.sum([r[k] for r in R],0))
z=np.array([r['log'] for r in R])
print(z[:,0].mean(0).round(5),z[:,0].std(0).round(5),z[:,-8:].mean((0,1)).round(5))
print('raw correct',sum(r['raw'][0][1]==r['order'] for r in R))
print('margin',np.mean([r['best'][1][0]-r['best'][0][0] for r in R]))
