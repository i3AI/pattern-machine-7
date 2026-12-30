from run import *
R=json.loads((here/'results.json').read_text())
refs=json.loads((here.parent/'452/results.json').read_text())
assert [v['seed'] for v in R]==list(range(43200,43220))
for v,ref in zip(R,refs):
    log=list(map(np.array,v['log']));hist=[];ex={(e['j'],e['k']):e for e in v['examples']}
    assert v['delta']<1e-9 and v['initial']==ref['initial']
    for j,visit in enumerate(stream(v['seed'],np.array(v['initial']))):
        for k,(x,y) in enumerate(visit):
            m=np.zeros((5,8))
            if hist:m[2]=hist[-1].mean(0)
            if len(hist)>1:
                h=np.stack(hist[-33:])
                t=h.mean(1)[1:]
                for l,z in enumerate((h.mean(1),h.reshape(len(h),-1))):
                    u=z[:-1]
                    m[l]=z[-1]@np.linalg.solve(u.T@u+.001*len(u)*np.eye(u.shape[1]),u.T@t)
                m[4]=-m[0]
            target=y[32::2];goal=target.mean(0)
            assert np.allclose(((m-goal)**2).mean(1),log[j][k,:5])
            assert np.isclose(((target-y[:16].mean(0))**2).mean(),log[j][k,9])
            if j<2:assert np.isclose(log[j][k,6],ref['log'][j][k][0])
            if (j,k) in ex:
                e=ex[j,k]
                if hist:assert np.array_equal(hist[-1],e['prev'])
                assert np.allclose(m,e['slow']) and np.array_equal(goal,e['goal'])
                assert np.array_equal(x[:16],e['x']) and np.array_equal(y[:16],e['y'])
                u=np.column_stack((np.ones(16),x[:16]));query=np.column_stack((np.ones(16),x[32::2]))
                assert np.array_equal(query,e['query']) and np.array_equal(target,e['target'])
                for l,i in enumerate((0,None,4,1)):
                    options=np.array(e['options'])
                    if i is not None:
                        extra=np.zeros((9,8));extra[0]=m[i]
                        options=np.vstack((options,extra[None]))
                    err=((u@options-y[:16])**2).sum((1,2))
                    p=np.exp((err.min()-err)/.6);p/=p.sum()
                    if i is not None:assert np.isclose(p[-1],log[j][k,10+[0,4,1].index(i)])
                    prior=np.average(options,axis=0,weights=p)
                    fit=np.linalg.lstsq(np.vstack([u,np.sqrt(24)*np.eye(9)]),np.vstack([y[:16],np.sqrt(24)*prior]),rcond=None)[0]
                    assert np.allclose(query@fit,e['pred'][l])
                assert np.allclose(((np.array(e['pred'])-target)**2).mean((1,2)),log[j][k,5:10])
            hist.append(y[:32])
    tests=score(log,ref)
    for key,val in tests.items():assert np.array_equal(v[key],val)
    print(v['seed'],*[np.where(np.logical_not(v[key]))[0].tolist() for key in ['slow','near','ret']],len(v['events']))
for key in ['passes','slow','near','ret','forecast','benefit','retained']:print(key,np.sum([v[key] for v in R],0))
for j,sl in [(2,slice(-32,None)),(9,slice(0,8)),(9,slice(-32,None))]:
    x=np.stack([np.array(v['log'][j])[sl].mean(0) for v in R])
    print(j,sl,x.mean(0).round(5),x.std(0).round(5))
