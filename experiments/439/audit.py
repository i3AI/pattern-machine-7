from run import *
R=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in R]==list(range(43200,43220))
for r in R:
    assert r['delta']<1e-10
    visits=list(stream(r['seed'],np.array(r['initial'])))
    y=np.vstack([v for v,t in visits]);x=inputs(r['initial'],y)
    w=np.array(r['w'])
    def forecast(t,a,b):
        h=x[a:b]
        s=np.linalg.solve(h.T@h+.001*len(h)*np.eye(9),h.T@y[a:b])[1:]
        return x[t,1:]@(np.column_stack([np.ones(8),s])@w)
    for e in r['examples']:
        t=e['t'];p=np.array(e['pred']);g=np.array(e['weights'])
        assert np.array_equal(x[t],e['x']) and np.array_equal(y[t],e['y'])
        for i,(d,k) in enumerate(plans):
            b=t-(t-k)%d
            assert np.allclose(p[i],forecast(t,b-d,b) if b-d>=k else 0)
        ends=[t//N*N+a for a in visits[t//N][1] if a<=t%N]
        assert np.allclose(p[14],forecast(t,*ends[-2:]) if len(ends)>=2 else 0)
        assert np.allclose(p[12],0) and np.allclose(p[13],p[:13].mean(0))
        assert np.allclose(p[15],(p[:13]*g).sum(0)) and np.allclose(g.sum(0),1)
        assert np.allclose(g.mean(1),r['weight'][t//N][t%N//8])
    p=np.stack([schedule(x,y,w,list(range(k,len(y),d))) for d,k in plans]+[np.zeros_like(y)])
    b,g=mix(p,y)
    assert np.allclose(g.mean(2).T,np.array(r['weight']).reshape(-1,13))
    assert np.allclose(np.array(r['loss'])[:,:,-1],((b-y)**2).reshape(5,-1,64).mean(2))
    y2=y.copy();y2[5112:]+=1
    q=np.stack([schedule(inputs(r['initial'],y2),y2,w,list(range(k,len(y),d))) for d,k in plans]+[np.zeros_like(y)])
    assert np.array_equal(mix(q,y2)[0][:5113],b[:5113])
    z=np.mean(r['loss'],1)
    assert np.allclose(z,r['scores'])
    a=(z[0]+z[1]+z[4])/3
    checks=[a[15]/a[13]<=.8,a[15]/a[:12].min()<=.8,all(z[[0,1,4],15]<.65),(a[15]-.05)/1.5<=a[14]]
    assert checks==r['checks'] and all(checks)==r['passes'] and (z[3,15]/z[3,12]<=1.05)==r['white'] and (z[2,15]<.65)==r['unseen']
    print(r['seed'],np.where(np.logical_not(checks))[0],r['white'],r['unseen'],z[:,15].round(3))
for k in ('passes','checks','white','unseen'):print(k,np.sum([r[k] for r in R],0))
s=np.stack([r['scores'] for r in R]);a=s[:,[0,1,4]].mean(1)
print('overall',a.mean(0).round(5),a[:,:12].min(1).mean())
print('means',s.mean(0)[:,12:].round(5),'sd',s.std(0)[:,15].round(5))
print('early',np.array([r['loss'] for r in R])[:,:,:16,15].mean((0,2)))
g=np.stack([r['weight'] for r in R]).mean((0,2))
print('mass',g[:,:12].reshape(5,3,4).sum(2),g[:,12])
