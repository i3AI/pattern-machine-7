from run import *
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
for name in ['original','unequal']:
    data=[a[name] for a in R]
    for a,r in zip(R,data):
        seed=a['seed'];d=np.array(r['d']);hat=np.array(r['hat'])
        assert r['delta']<1e-8
        g=[]
        l=np.array(r['log']);ex={(v['i'],v['k']):v for v in r['examples']}
        stream=world(seed,d) if name=='unequal' else base.world(seed)
        t=0
        for i,j,k,n,x,y,left,right,z,_ in stream:
            if i<6:
                h=np.column_stack([np.ones(64),x])
                m,p=[np.linalg.solve(u.T@u+.032*np.eye(9),u.T@v)[1:] for u,v in zip(np.split(h,2),np.split(y,2))]
                g.append(m.T@p)
                continue
            if (i,k) in ex:
                e=ex[i,k]
                assert np.allclose(e['x'],x[32]) and np.allclose(e['target'],y[32])
                maps=np.array(e['maps'])
                assert np.allclose(maps[0],np.linalg.solve(x[:16].T@x[:16]+2*np.eye(8),x[:16].T@y[:16]))
                assert np.allclose(e['pred'],x[32]@maps) and np.allclose(l[t,4:],((x[32::2]@maps-y[32::2])**2).mean((1,2)))
                for q,trace in enumerate(e['trace'],1):
                    up=np.array(trace['up'])
                    assert np.allclose((x[:16].T@x[:16]+24*np.eye(8))@maps[q],x[:16].T@y[:16]+24*np.array(trace['center']))
                    if q in (4,5,6):assert np.allclose(up.T@up,d@d if q==5 else hat@hat)
                    if q==3:assert np.isclose(np.linalg.norm(up),np.linalg.norm(hat))
                    if q==7:assert np.allclose(trace['a'],left) and np.allclose(trace['b'],right)
                    if q<7:
                        path=Path(np.array(r['weights']),np.array(trace['a']),np.array(trace['b']),d if q==5 else hat,names[q])
                        alt=y.copy();alt[16:]=0
                        assert np.allclose(path.step(x[:16],alt[:16],maps[0])[0],maps[q])
            t+=1
        C=np.mean(g,0);assert np.allclose((C+C.T)/2,hat@hat)
        assert np.isclose(r['error'],np.linalg.norm(hat@hat-d@d)/np.linalg.norm(d@d))
        avg=l[:,4:].mean(0)
        tails=np.stack([l[(l[:,1]==j)&(l[:,2]+8>=l[:,3]),4:].mean(0) for j in range(3)])
        assert np.allclose(tails,r['late']) and np.allclose(avg,r['avg'])
        for k in range(3,7):
            checks=[avg[k]/avg[0]<=.85,avg[k]/avg[1]<=.9,(avg[k]-.02)/avg[7]<=1.25,*(tails[:,k]/tails[:,0]<=1.10)]
            assert checks==r['checks'][k-3] and all(checks)==r['passed'][k-3]
        assert r['viable']==(avg[7]/avg[0]<=.8) and r['directional']==(avg[4]/avg[3]<=.9) and r['recursive']==(avg[4]/avg[6]<=.9)
        print(seed,''.join(str(int(v)) for v in r['passed']),np.where(np.logical_not(r['checks'][1]))[0])
    print(name)
    for key in ('passed','checks','viable','directional','recursive'):print(key,np.sum([r[key] for r in data],0))
    for key in ('avg','late','error'):
        z=np.array([r[key] for r in data]);print(key,z.mean(0).round(5),z.std(0).round(5))
