from run import *
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
for r,b in zip(R,json.loads((here.parent/'451/results.json').read_text())):
    assert r['delta']<1e-9 and r['events']==b['events']
    z=list(map(np.array,r['log']));hist=[]
    for i,visit in enumerate(old.stream(r['seed'],np.array(r['initial']))):
        assert np.allclose(z[i][:,3:7],np.array(b['visits'][i])[:,[0,2,5,7]])
        for k,(x,y) in enumerate(visit):
            if k in (0,2,len(visit)-1):
                idx=i*3+{0:0,2:1,len(visit)-1:2}[k];e=r['examples'][idx]
                maps=np.array(e['options'])
                assert np.allclose(maps[3:,1:],b['examples'][idx]['maps'])
                if hist:
                    u,v=map(np.vstack,zip(*hist[-16:]))
                    X=np.column_stack([np.ones(len(u)),u])
                    assert np.allclose(maps[1],np.linalg.solve(X.T@X+2*np.eye(9),X.T@v))
                else:assert not maps[1].any()
                h=np.column_stack([np.ones(64),x]);u=h[:16];q=h[32::2]
                assert np.array_equal(q[0],e['x']) and np.array_equal(y[32],e['target'])
                for w,key,j in ((maps,'p',0),(maps[:3],'q',2)):
                    err=((u@w-y[:16])**2).sum((1,2))
                    p=np.exp((err.min()-err)/.6);p/=p.sum()
                    assert np.allclose(p,e[key])
                    if j==0:assert np.isclose(p[3:].sum(),z[i][k,7])
                    c=np.average(w,axis=0,weights=p)
                    estimate=c+u.T@np.linalg.solve(u@u.T+24*np.eye(16),y[:16]-u@c)
                    for mat,col in ([(estimate,j),(c,1)] if j==0 else [(estimate,2)]):
                        assert np.isclose(((q@mat-y[32::2])**2).mean(),z[i][k,col]) and np.allclose(q[0]@mat,e['pred'][col])
                assert np.allclose(np.array(e['pred'])[3:],np.array(b['examples'][idx]['pred'])[[0,2,5,7]])
            hist.append((x[:32],y[:32]))
    d=np.stack([(z[j][32:].mean(0)+z[j+2][32:].mean(0))/2 for j in (0,1)])
    a=np.stack([v[2:10].mean(0) for v in z[4:]])
    l=np.stack([v[32:].mean(0) for v in z[4:]])
    for j,key in enumerate(['revised','direct']):
        tests=[(d[0,j]-.01)/1.15<=d[0,5],(d[1,j]-.01)/1.15<=d[1,6],*((a[:,j]-.01)/1.15<=a[:,3]),*((l[:,j]-.01)/1.15<=l[:,3])]
        assert tests==r['tests'][j] and all(tests)==r[key]
    m=np.vstack([d,l]);assert np.array_equal(m[:,0]/m[:,2]<=.9,r['gain'])
    print(r['seed'],*[np.where(np.logical_not(t))[0] for t in r['tests']])
for k in ('tests','gain','revised','direct'):print(k,np.sum([r[k] for r in R],0))
for k in ('domains','early','late'):
    z=np.array([r[k] for r in R]);print(k,z.mean(0).round(5),z.std(0)[:,0].round(5))
print('first',np.mean([[np.array(z)[:2].mean(0) for z in r['log'][4:]] for r in R],0))
