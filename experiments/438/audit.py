from run import *
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
for r in R:
    assert r['delta']<1e-10
    z=np.array(r['log'])
    assert z.shape==(896,16) and np.isfinite(z).all() and np.all((z[:,13:]>=0)&(z[:,13:]<=1))
    e={d['t']:d for d in r['examples']}
    last=np.array(e[0]['x'][1:])
    sums=np.zeros((9,9));xy=np.zeros((9,8))
    prev=np.array(e[0]['states'])
    for t,(y,truth) in enumerate(blocks(r['seed'],last)):
        x=np.vstack([last,y[:-1]])
        last=y[-1]
        assert np.allclose([np.mean(y**2),np.mean((truth-y)**2),np.mean((x@prev[0,:,1:]-y)**2)],z[t,[8,9,1]])
        h=np.column_stack([np.ones(64),x])
        s=np.linalg.solve(h.T@h+.064*np.eye(9),h.T@y)[1:]
        c=x.T@y/64
        u=prev[0]
        w=np.linalg.solve(sums+.008*t*np.eye(9),xy) if t else np.zeros((9,8))
        assert np.isclose(z[t,4],np.mean((x@(u@w)-y)**2))
        if t in e:
            d=e[t]
            assert np.allclose(d['states'],prev) and np.allclose(d['truth'],[s,c])
            assert np.allclose(d['ideal'],truth[0]) and np.allclose(d['target'],y[0]) and np.allclose(d['x'],h[0])
            maps=np.array(d['maps'])
            assert np.allclose(maps[2],u@w)
            assert np.allclose(z[t,10:13],((maps-[s,c,s])**2).mean((1,2)))
            p=np.array(d['forecasts']);g=np.array(d['weights'])
            assert np.allclose(p[1],x[0]@u[:,1:]) and np.allclose(p[2:5],x[0]@maps)
            assert np.allclose(p[5:],p[0]+g*(p[2:5]-p[0])) and np.allclose(g.mean(1),z[t,13:])
        sums+=u.T@u;xy+=u.T@s
        prev=np.stack([np.column_stack([np.ones(8),a]) for a in [s,c]])
    values=[v.mean(0) for v in np.split(z,[512,640,768])]
    assert np.allclose(values,r['means'])
    _,a,b,c=values
    tests=[v[5]/v[i]<=.75 for v in (a,c) for i in (0,1)]+[(b[5]-.01)/b[0]<=1.1]
    gains=[a[5]/a[k]<=.9 for k in (6,7)]
    assert tests==r['checks'] and gains==r['gains'] and r['passes']==all(tests) and r['advantage']==all(gains)
    print(r['seed'],np.where(np.logical_not(tests))[0],gains,np.round(a[5:8],4))
for k in ('passes','advantage','checks','gains'):print(k,np.sum([r[k] for r in R],0))
m=np.stack([r['means'] for r in R])
print('means',m.mean(0).round(5));print('sd',m.std(0).round(5))
