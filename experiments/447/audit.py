from run import *
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
summary=[]
for r in R:
    l=np.array(r['log']);w=np.array(r['weights']).reshape(6,3,8,8)
    assert r['delta']<1e-9 and np.isfinite(l).all()
    idx=0
    for i,j,k,n,x,y,a,b,z,law in old.prev.world(r['seed']):
        if i<6:continue
        if idx==0:hist=[(a,b)]*3
        X=x[:16];Y=y[:16]
        def fit(m,p):
            return m+X.T@np.linalg.solve(X@X.T+p*np.eye(16),Y-X@m)
        zero=np.zeros((8,8));maps=[fit(zero,2)]
        for left,right in hist+[(a,b)]:
            h=right@w[:,0]+left@w[:,1]@right+right@w[:,2]@left
            err=((X@h-Y)**2).sum((1,2))
            center=np.average(h,axis=0,weights=np.exp((err.min()-err)/.6))
            maps.append(fit(center,24))
        maps=np.stack(maps+[zero])
        u,_,v=np.linalg.svd(maps[3])
        hist=[(pair[1],s) for pair,s in zip(hist,[maps[0],maps[2],.9*u@v])]
        assert np.allclose(l[idx,4:10],((x[32::2]@maps-y[32::2])**2).mean((1,2)),rtol=1e-5,atol=1e-7)
        assert np.array_equal(l[idx,:4],[i,j,k,n])
        idx+=1
    for e in r['examples']:
        assert np.allclose(e['pred'],np.array(e['x'])@e['maps'])
        assert all(np.isclose(sum(v['p']),1) for v in e['trace'])
        if e['k']==0:
            q=Loop(w.reshape(6,-1),e['trace'][0]['a'],e['trace'][0]['b'])
            q.history=[(np.array(d['a']),np.array(d['b'])) for d in e['trace'][:3]]
            m,up,_=q.step(np.array(e['seen']),np.array(e['truth']),(zero,zero))
            assert np.allclose(m[:4],e['maps'][:4]) and np.allclose(up,e['up'])
    assert idx==len(l)
    avg=l[:,4:10].mean(0);tail=np.array([l[(l[:,1]==j)&(l[:,2]+8>=l[:,3]),4:10].mean(0) for j in range(3)])
    for k,key in [(2,'loop'),(3,'shape')]:
        t=[avg[k]/avg[0]<=.85,avg[k]/avg[1]<=.90,(avg[k]-.02)/avg[4]<=1.25,*(tail[:,k]/tail[:,0]<=1.10)]
        assert t==r['checks'][k-2] and all(t)==r[key]
    assert r['viable']==(avg[4]/avg[0]<=.8)
    print(r['seed'],np.where(np.logical_not(r['checks'][0]))[0],np.where(np.logical_not(r['checks'][1]))[0])
    summary.append([l[:,4:].mean(0),*[l[m,4:].mean(0) for m in (l[:,2]==0,l[:,2]==l[:,3]//2,l[:,2]>=l[:,3]-8)],*[l[l[:,1]==j,4:].mean(0) for j in range(3)]])
for k in ('loop','shape','viable','checks'):print(k,np.sum([r[k] for r in R],0))
print(np.mean(summary,0).round(5),np.std(summary,0)[0].round(5))
