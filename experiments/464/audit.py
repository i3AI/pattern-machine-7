from run import *
R=json.loads((here/'results.json').read_text())
assert [v['seed'] for v in R]==list(range(43200,43220))
for z in R:
    bank=np.stack([np.zeros((8,8)),*z['bank']]);snap=np.stack([np.zeros((8,8)),*z['snap']])
    r=np.random.default_rng([z['seed'],461]);r.normal(size=8);sign=r.choice([-1.,1.],8)
    for j,(data,row) in enumerate(zip(devices(z['seed']),z['rows'])):
        x,y,u,v,q,t,h,w=data
        if j<4:assert np.allclose(h@w,.94*(-1)**j*sign*np.roll(h,1,axis=2))
        if j in [2,3]:
            assert np.allclose(row['avg'],4*np.array(z['rows'][j-2]['avg']))
            assert row['idx']==z['rows'][j-2]['idx']
        assert not np.shares_memory(u,q)
        H=np.stack([np.linalg.lstsq(np.vstack([a,np.sqrt(.032)*np.eye(8)]),np.vstack([b,np.zeros((8,8))]),rcond=None)[0] for a,b in zip(x,y)])
        def choose(opts):
            k=np.array([np.linalg.norm(u@o-v,axis=(1,2)) for o in opts]).argmin(0)
            return np.stack(opts)[k,np.arange(len(k))],k
        opts=[H@m for m in bank]
        p,k=choose(opts);assert np.array_equal(k,row['idx'])
        assert np.array_equal(np.array(row['correct']),k==np.stack([np.linalg.norm((o-h@w)*scale[None,:,None],axis=(1,2)) for o in opts]).argmin(0))
        prior=[p,H*0,H,H@z['life'],choose([H@m for m in snap])[0],choose([x.transpose(0,2,1)@y@m/32 for m in bank])[0],
               choose([np.roll(np.roll(H,3,axis=-1)@m,-3,axis=-1) for m in bank])[0],H@w]
        def update(m):
            return q@(m+u.transpose(0,2,1)@np.linalg.solve(u@u.transpose(0,2,1)+2*np.eye(2),v-u@m))
        hy=np.stack([update(o) for o in opts],1)
        best=((hy-t[:,None])**2).mean((2,3)).argmin(1);assert np.array_equal(best,row['best'])
        pred=np.stack([update(a) for a in prior]+[hy[np.arange(len(x)),best]],1)
        loss=((pred-t[:,None])**2).mean(3)
        assert np.allclose(loss.mean(2),row['loss']) and np.allclose(loss[:,:,0],row['first']) and np.allclose(loss.mean((0,2)),row['avg'])
        assert np.isclose(row['lower'],((q@(H-h))**2).mean())
        for e in row['examples']:
            for key,val in [('x',x),('y',y),('u',u),('v',v),('q',q),('target',t),('pred',pred),('before',q@H),('old',q@h)]:
                assert np.allclose(e[key],val[e['i']])
    for key,value in score(z['rows']).items():assert np.array_equal(z[key],value)
    print(z['seed'],np.where(~np.array(z['checks']).all(1))[0],z['first'],z['safe'],np.round([a['avg'][0] for a in z['rows']],3))
for k in ['passes','first','safe','simple','opportunity','checks']:print(k,np.sum([z[k] for z in R],0))
for j in (0,1,4):
    rows=[z['rows'][j] for z in R]
    a=np.array([z['avg'] for z in rows]);print(j,a.mean(0).round(4),a.std(0).round(4))
    b=np.stack([z['loss'] for z in rows]);print('first',np.array([z['first'] for z in rows]).mean((0,1)).round(4))
    print('lower',np.mean([z['lower'] for z in rows]),'correct',np.mean([z['correct'] for z in rows]),'zero',np.mean(np.array([z['idx'] for z in rows])==0),'help/harm',np.sum(b[:,:,0]<b[:,:,1]),np.sum(b[:,:,0]>b[:,:,1]))
