from run import *
def read(n):
    return json.loads((here.parent/str(n)/'results.json').read_text())
R=read(440)
assert [r['seed'] for r in R]==list(range(43200,43220))
for r,c,e in zip(R,read(437),read(439)):
    assert r['delta']<1e-10 and max(r['counts'])<=28
    y=np.vstack(extension(r['seed'],np.array(r['initial'])))
    x=prior.inputs(r['initial'],y)
    log=np.array(r['log'])
    schedules=np.stack([prior.schedule(x,y,np.array(e['w']),list(range(k,len(y),d))) for d,k in prior.plans]+[np.zeros_like(y)])
    adaptive,g=prior.mix(schedules,y)
    assert np.allclose(((y-adaptive)**2).reshape(8,512,64).mean(2),log[:,:,3])
    for j,demo in enumerate(r['examples']):
        t=4096*(j//3)+[0,64,4032][j%3]
        assert np.array_equal(demo['x'],x[t]) and np.array_equal(demo['target'],y[t])
        assert np.allclose(demo['g'],g[:,t//8]) and np.allclose(demo['inner'],schedules[:,t])
        q=np.array(demo['outputs'])
        assert np.allclose(q[3],adaptive[t]) and np.allclose(q[2],0)
        assert np.allclose(q[4],q[:4].mean(0))
        for key,i,n in [('f',6,4),('h',5,3)]:
            weights=np.array(demo[key])
            assert np.allclose(weights.sum(0),1) and np.allclose(q[i],(q[:n]*weights).sum(0))
        if t>=128:
            h=x[t-128:t]
            recent=x[t]@np.linalg.solve(h.T@h+.128*np.eye(9),h.T@y[t-128:t])
            assert np.allclose(recent,q[1])
    s=log.mean(1)
    assert np.allclose(s,r['scores']) and np.allclose(log[:,:,7:].sum(2),1)
    tests=[]
    for a in ((s[0]+s[1]+s[2]+s[4])/4,s[7]):tests.append(a[6]/a[5]<=.8 and (a[6]-.01)/a[3]<=1.2)
    tests.extend([s[3,6]/s[3,2]<=1.05,*((s[5:7,6]-.005)/s[5:7,5]<=1.1)])
    def check(key,a,b):
        return (log[5:7,a:b,6].mean(1)-.005)/1.2<=np.array(c[key])[18:,4,0]
    tests.extend(check('late',448,512))
    early=check('early',8,32)
    assert tests==r['checks'] and r['passes']==all(tests) and r['early']==early.tolist() and r['rapid']==all(early)
    print(r['seed'],np.where(np.logical_not(tests))[0],early,log[5:7,8:32][:,:,[0,5,6]].mean(1).round(3).ravel())
for k in ('passes','rapid','checks','early'):print(k,np.sum([r[k] for r in R],0))
z=np.array([r['log'] for r in R])
print('means',z.mean((0,2)).round(5),'sd',z.mean(2).std(0)[:,6].round(5))
print('transfer',z[:,[0,1,2,4]].mean((0,1,2)).round(5))
for sl in (slice(0,8),slice(8,32),slice(-64,None)):
    print(sl,z[:,5:7,sl].mean((0,2)).round(5))
