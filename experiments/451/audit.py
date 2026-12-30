from run import *
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
for r in R:
    assert r['delta']<1e-9
    v=list(map(np.array,r['visits']));hist=[]
    assert [z.shape for z in v]==[(64,8)]*4+[(48,9)]*4
    assert all(min(a[-2:])>=.01 for a in r['events'])
    for i,visit in enumerate(stream(r['seed'],np.array(r['initial']))):
        for k,(x,y) in enumerate(visit):
            u=x[:16];t=y[:16];q=x[32::2];truth=y[32::2]
            local=u.T@np.linalg.solve(u@u.T+2*np.eye(16),t)
            assert np.allclose(v[i][k,[2,3,4,6]],np.mean((np.stack([q@local,q*0,q,np.tile(t.mean(0),(16,1))])-truth)**2,(1,2)))
            if k in (0,2,len(visit)-1):
                e=r['examples'][i*3+{0:0,2:1,len(visit)-1:2}[k]]
                h=np.column_stack([np.ones(len(q)),q])
                assert np.array_equal(h[0],e['x']) and np.array_equal(truth[0],e['y'])
                estimates=np.array(e['est'])
                assert np.allclose(h[0]@estimates,e['pred']) and np.allclose(((h@estimates-truth)**2).mean((1,2)),v[i][k])
                a,b=map(np.vstack,zip(*(hist[-16:]+[(u,t)])))
                a=np.column_stack([np.ones(len(a)),a])
                assert np.allclose(np.linalg.solve(a.T@a+2*np.eye(9),a.T@b),estimates[7])
                err=((u@np.array(e['maps'])-t)**2).sum((1,2));p=np.exp((err.min()-err)/.6)
                assert np.allclose(p/p.sum(),e['p'])
                c=np.average(e['maps'],axis=0,weights=p)
                assert np.allclose(c+u.T@np.linalg.solve(u@u.T+24*np.eye(16),t-u@c),estimates[0,1:])
                if hist:
                    a,b=hist[-1]
                    assert np.allclose(np.linalg.solve(a.T@a+2*np.eye(8),a.T@b),estimates[5,1:])
            hist.append((x[:32],y[:32]))
    d=np.mean([a[-32:].mean(0) for a in v[:4]],axis=0)
    domains=np.array([(v[i][32:].mean(0)+v[i+2][32:].mean(0))/2 for i in (0,1)])
    assert np.allclose(domains,r['domains'])
    comp=((domains[:,0]-.01)/1.1<=domains[:,2])&(domains[:,0]/domains[:,3]<=.9)
    assert comp.tolist()==r['comp'] and (domains[:,0]/domains[:,1]<=.9).tolist()==r['gain']
    tests=[]
    for key,sl in [('early',slice(2,10)),('late',slice(32,None))]:
        s=np.array([z[sl].mean(0) for z in v[4:]])
        assert np.allclose(s,r[key])
        tests.append((s[:,0]-.01)/1.2<=s[:,8])
    assert np.array_equal(tests,r['retain']) and r['kept']==np.all(tests) and r['passes']==(all(comp) and np.all(tests))
    print(r['seed'],comp,r['gain'],np.argwhere(np.logical_not(tests)).tolist())
for key in ('comp','gain','kept','passes','retain'):print(key,np.sum([r[key] for r in R],0))
for key in ('domains','historical','early','late'):
    z=np.array([r[key] for r in R]);print(key,z.mean(0).round(5));print('sd',z.std(0)[...,0].round(5))
print('first two',np.mean([[np.array(z)[:2].mean(0) for z in r['visits'][4:]] for r in R],0)[:,[0,8]])
print('writes',np.mean([np.bincount([e[0] for e in r['events']],minlength=8) for r in R],0))
