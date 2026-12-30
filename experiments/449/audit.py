from run import *
from pm7.integrated.r449.learning import design,project
R,B=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (449,448)]
assert [a['seed'] for a in R]==list(range(43200,43220))
for key in ('original','unequal'):
    data=[r[key] for r in R]
    for row,prior in zip(R,B):
        seed=row['seed'];r=row[key];l=np.array(r['log'])
        assert np.allclose(l[0,0,1:4],l[0,0,1]) and np.isfinite(l).all()
        d,hat,w=[np.array(prior[key][k]) for k in ('d','hat','weights')]
        seq=stream(seed,d);a,b,op=next(seq)
        models=[Learner(w,hat,a,b,m) for m in names[2:4]]
        history=[[],[]]
        examples={e['t']:e for e in r['examples']}
        for t,(x,y) in enumerate(seq):
            if t in examples:
                e=examples[t]
                assert np.allclose(e['x'],x[32]) and np.allclose(e['target'],y[32])
                for j,(maps,weights) in enumerate(zip(e['alternatives'],e['weights'])):
                    h=design(*map(np.array,e['history'][j]))
                    assert np.allclose((w@h.T).reshape(-1,8,8),maps[:len(w)])
                    if t==16 and j in (2,3):
                        xx,yy=zip(*history[j-2]);xx=np.vstack(xx);yy=np.hstack(yy)
                        sol=np.linalg.solve(xx.T@xx+.001*len(xx)*np.eye(192),xx.T@yy)
                        assert np.allclose(h@sol,np.ravel(maps[-1]))
                    p=np.exp(-((x[:16]@np.array(maps)-y[:16])**2).sum((1,2))/.6)
                    assert np.allclose(p/p.sum(),weights)
                    c=np.average(maps,axis=0,weights=weights)
                    m=c+x[:16].T@np.linalg.solve(x[:16]@x[:16].T+24*np.eye(16),y[:16]-x[:16]@c)
                    assert np.allclose(x[32]@m,e['pred'][j])
                    assert np.isclose(((x[32::2]@m-y[32::2])**2).mean(),l[t//48,t%48,j])
                assert np.allclose(e['pred'][-1],x[32]@np.linalg.solve(x[:16].T@x[:16]+2*np.eye(8),x[:16].T@y[:16]))
            if t<16:
                clean=y.copy();clean[32:]=np.nan
                for j,v in enumerate(models):
                    h=design(v.a,v.b)
                    _,_,maps=v.predict(x[:16],clean[:16])
                    if j:
                        history[j].append((np.kron(x[16:32],np.eye(8))@h,clean[16:32].ravel()))
                    else:
                        prob=np.exp(-((x[:32]@maps-clean[:32])**2).sum((1,2))/.6)
                        c=np.average(maps,axis=0,weights=prob)
                        m=np.linalg.solve(x[:32].T@x[:32]+24*np.eye(8),x[:32].T@clean[:32]+24*c)
                        history[j].append((h,project(m,hat).ravel()))
                    v.learn(x[16:32],clean[16:32])
        s=l[:,32:].mean(1);a=s[[0,2,4]].mean(0);o=s[[1,3,5]]
        assert np.allclose(s,r['late']) and r['gain']==(a[3]/a[2]<=.9) and r['viable']==(a[4]/a[1]<=.8)
        for j,k in enumerate(['belief','evidence']):
            tests=[a[2+j]/a[1]<=.85,a[2+j]/a[5]<=.85,(a[2+j]-.02)/a[4]<=1.30,*((o[:,2+j]-.01)/o[:,0]<=1.15)]
            assert tests==r['checks'][j] and all(tests)==r[k]
        print(seed,*[''.join(map(str,np.where(np.logical_not(t))[0])) or '-' for t in r['checks']],r['viable'],r['gain'])
    for k in ('viable','belief','evidence','gain','checks'):print(k,np.sum([r[k] for r in data],0))
    z=np.array([r['log'] for r in data])
    for sl in (slice(0,8),slice(-16,None)):
        a=z[:,::2,sl].mean((1,2));print(sl,a.mean(0).round(5),a.std(0).round(5))
    print(z[:,1::2,-16:,:6].mean((0,2)).round(5))
