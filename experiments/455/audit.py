from run import *
R,B=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (455,452)]
assert [r['seed'] for r in R]==list(range(43200,43220))
agreement=[]
for r,base in zip(R,B):
    l=np.array(r['log']);assert r['delta']<1e-9
    for i,v in enumerate(old.stream(r['seed'],np.array(base['initial']))):
        for j,k in enumerate((0,2,len(v)-1)):
            x,y=v[k];x=np.column_stack([np.ones(64),x])
            e=r['examples'][i*3+j];u=x[:16:2];t=y[:16:2];q=x[32::2];truth=y[32::2]
            assert np.array_equal(u,e['inputs']) and np.array_equal(t,e['outputs']) and np.array_equal(q[0],e['x']) and np.array_equal(e['target'],truth[0])
            m=np.array(e['options'])
            assert np.array_equal(m,base['examples'][i*3+j]['options'])
            for name,order in zip(methods,e['orders']):
                reads=[]
                def reveal(k):
                    assert k==order[len(reads)] and k not in reads
                    reads.append(k)
                    return t[k] if not len(reads)==2 else t[k]+100
                assert inspect(m,u,reveal,name)==order and reads==order
            agreement.append(e['orders'][0][0]==e['orders'][1][0])
            forecasts=[]
            for ids in [*pairs,range(8),range(16)]:
                idx=np.array(ids)*(1 if len(ids)==16 else 2)
                h=x[idx];z=y[idx]
                err=((h@m-z)**2).sum((1,2));p=np.exp((err.min()-err)/.6)
                center=np.average(m,axis=0,weights=p)
                fit=center+h.T@np.linalg.solve(h@h.T+24*np.eye(len(ids)),z-h@center)
                forecasts.append(q@fit)
            loss=((np.stack(forecasts[:28])-truth)**2).mean((1,2))
            assert np.allclose(loss,e['errors']) and loss.argmin()==e['best']
            assert np.allclose(np.stack(forecasts[:28])[:,0],e['pairs'])
            ids=[pairs.index(tuple(sorted(o))) for o in e['orders']]
            out=np.stack([*[forecasts[a] for a in ids],forecasts[e['best']],q@m.mean(0),*forecasts[-2:]])
            assert np.allclose(e['pred'],out[:,0]) and np.allclose(l[i,j],np.r_[((out-truth)**2).mean((1,2)),loss.mean()])
    g=np.stack([l[idx].mean((0,1)) for idx in ([0,2],[1,3],[4,5,6,7])])
    a=g.mean(0)
    tests=[a[0]/a[7]<=.9,a[0]/a[1]<=.95,a[0]/a[2]<=.95,*((g[:,0]-.01)/g[:,7]<=1.1)]
    assert np.allclose(a,r['avg']) and np.allclose(g,r['groups']) and r['viable']==(a[3]/a[7]<=.9)
    assert tests==r['tests'] and all(tests)==r['passes']
    print(r['seed'],np.where(np.logical_not(tests))[0],r['viable'])
for k in ('tests','passes','viable'):print(k,np.sum([r[k] for r in R],0))
for k in ('groups','avg'):
    z=np.array([r[k] for r in R]);print(k,z.mean(0).round(5),z.std(0).round(5))
l=np.array([r['log'] for r in R])
print('first choice',np.mean(agreement))
print('by position',np.mean([l[:,0:4:2].mean((0,1)),l[:,1:4:2].mean((0,1)),l[:,4:].mean((0,1))],0).round(5))
