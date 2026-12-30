from run import *
R,B,C=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (450,448,449)]
assert [r['seed'] for r in R]==list(range(43200,43220))
for key in ('original','unequal'):
    data=[row[key] for row in R]
    for row,prior,ctrl in zip(R,B,C):
        r=row[key];l=np.array(r['log']);ev=r['events'];seed=row['seed']
        assert r['delta']<1e-9 and np.isfinite(l).all()
        assert np.array_equal(l[:,:,:6],np.array(ctrl[key]['log'])[:,:,:6])
        times=[v[0] for v in ev]
        assert all(0<=i<j<6 and cost>=0 and min(a,b)>=.01 for t,i,j,cost,a,b in ev)
        assert np.all(np.diff([-1,*times])>=18)
        mass=l[:,:,9].ravel()
        assert np.array_equal(np.where(np.diff(mass)>0)[0]+1,times)
        assert np.all(np.isin(np.diff(mass),[0,1024]))
        first=times[0]+1 if times else 288
        flat=l.reshape(-1,10)
        assert np.allclose(flat[:first,2],flat[:first,6])
        seq=old.stream(seed,np.array(prior[key]['d']));next(seq)
        examples={e['t']:e for e in r['examples']}
        for t,(x,y) in enumerate(seq):
            if t not in examples:continue
            e=examples[t];m=np.array(e['maps']);X=x[:16];Y=y[:16]
            assert np.array_equal(x[32],e['prior']['x']) and np.array_equal(y[32],e['prior']['target'])
            assert len(m)==7
            for j,v in enumerate((m,m[:-1])):
                err=((X@v-Y)**2).sum((1,2))
                p=np.exp((err.min()-err)/.6);p/=p.sum()
                if not j:assert np.allclose(p,e['weights'])
                c=np.average(v,axis=0,weights=p)
                est=c+X.T@np.linalg.solve(X@X.T+24*np.eye(16),Y-X@c)
                assert np.allclose(x[32]@est,e['pred'][j])
                assert np.isclose(np.mean((x[32::2]@est-y[32::2])**2),flat[t,6+j])
        a=(l[2,:8].mean(0)+l[4,:8].mean(0))/2
        late=l[1:,32:].mean(1)
        tests=[bool(times and min(times)<96),a[6]/a[2]<=.7,a[6]/a[5]<=.9,(a[6]-.02)/a[4]<=1.35,*((late[:,6]-.01)/late[:,2]<=1.15)]
        assert tests==r['tests'] and all(tests)==r['passes'] and r['viable']==(a[4]/a[5]<=.75) and r['stored']==(a[7]/a[2]<=.75)
        print(seed,np.where(np.logical_not(tests))[0],r['stored'],len(ev),times[:1],a[[2,6,7]].round(3))
    for k in ('viable','passes','stored','tests'):print(k,np.sum([r[k] for r in data],0))
    z=np.array([r['log'] for r in data])
    for visits,sl in [([0],slice(0,8)),([2,4],0),([2,4],slice(0,8)),([2,4],slice(-16,None))]:
        a=z[:,visits,sl].reshape(20,-1,10).mean(1)
        print(visits,sl,a.mean(0).round(5),a.std(0)[6:8].round(5))
    print('late old',z[:,1::2,32:,:8].mean((0,2)).round(5),'events',np.mean([len(r['events']) for r in data]))
