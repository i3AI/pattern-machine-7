from run import *
R=json.loads((here/'results.json').read_text())
assert [v['seed'] for v in R]==list(range(43200,43220))
def apply(a,b,w):
    l,u,v=w.reshape(3,8,8)
    return b@l+a@u@b+b@v@a
def solve(seq):
    h=np.vstack([e[0] for e in seq]);t=np.hstack([e[1] for e in seq])
    return np.linalg.solve(h.T@h+.001*len(h)*np.eye(192),h.T@t)
first=[]
for r in R:
    l=np.array(r['log']);ex={(e['i'],e['k']):e for e in r['examples']}
    where=np.where(l[:,-1])[0]
    assert np.all(np.diff(where)>=10) and where[0]==9 and len(where)<=6
    assert np.array_equal(l[:,-1].cumsum(),l[:,-2])
    hist=[];saved=[];last=None;labels=[[] for _ in range(3)]
    for idx,(i,j,k,n,x,y,a,b,z,law) in enumerate(world(r['seed'])):
        assert np.array_equal(l[idx,:4],[i,j,k,n])
        h=design(a,b)
        if (i,k) in ex:
            d=ex[i,k];m=np.array(d['maps'])
            assert np.allclose(x[0],d['x']) and np.allclose(y[0],d['target'])
            assert np.allclose(x[0]@m,d['out']) and np.allclose(((x@m-y)**2).mean((1,2)),l[idx,4:10])
            assert np.allclose(m[2],np.einsum('i,ijk->jk',d['weights'],d['stored']))
            if idx:
                assert np.allclose(m[1],apply(a,b,solve(hist[-8:])))
                if k==1 and i==4:assert np.allclose(m[0],apply(a,b,solve(hist)))
            if k==1:assert np.allclose(m[3],apply(a,b,solve(labels[j])))
            for w,q in zip(saved,d['stored'][1:]):assert np.allclose(q,apply(a,b,w))
        if l[idx,-1]:
            w=solve(hist[-9:-1])
            for hh,_,xx,yy in [hist[-1],(h,None,x,y)]:
                loss=lambda q:np.mean((xx@(hh@q).reshape(8,8)-yy)**2)
                assert all(loss(v)-loss(w)>=.01-1e-9 for v in saved)
            saved.append(w)
        hist.append((h,z.ravel(),x,y));labels[j].append(hist[-1])
    vs=[l[l[:,0]==i] for i in range(12)]
    tail=np.stack([np.mean([a[-8:,4:11].mean(0) for a in vs if a[0,1]==j],0) for j in range(3)])
    e=np.mean([a[1:4,4:11].mean(0) for a in vs[3:]],0)
    first.extend(a[0,4:11] for a in vs[3:])
    assert np.allclose(e,r['early']) and np.allclose(tail,r['late'])
    tests=[*((tail[:,2]-.02)/1.3<=tail[:,3]),(e[2]-.02)/1.5<=e[3],e[2]/e[0]<=.8,e[2]/e[1]<=.8]
    assert tests==r['checks'] and r['passes']==all(tests) and r['viable']==all(tail[:,3]<.4)
    print(r['seed'],np.where(np.logical_not(tests))[0],len(saved),e[[2,3,6]].round(3))
for key in ('checks','passes','viable'):print(key,np.sum([r[key] for r in R],0))
for key in ('early','late'):
    z=np.array([r[key] for r in R]);print(key,z.mean(0).round(5),z.std(0).round(5))
print('first',np.mean(first,0),'admissions',np.mean([len(r['admit']) for r in R]))
