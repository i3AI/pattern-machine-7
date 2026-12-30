from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    ops,x,m,pos,sign,order,rev,ref=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    assert (m.sum(2)==6).all()
    with np.load(here.parent/f'842/raw{k}.npz') as old:
        assert np.allclose(d['F'][0],old['F'][-1]) and np.allclose(d['S'][0],old['S'][-1])
        if k==0:
            alt=observe(old,ops,x[:99],m[:99],pos,sign,order,1-rev,ref)
            assert np.array_equal(alt['P'][0],d['P'][0])
            for a in [192,384]:
                alt=observe(old,ops,x[:a],m[:a],pos,sign,order,rev,ref)
                assert np.array_equal(alt['P'],d['P'][:a])
                assert np.allclose(probe(alt['fast'],alt['slow'],*ref),d['probes'][a//192])
    prevpose=np.broadcast_to(np.arange(12),(7,12))
    reg=[]
    for i,z in enumerate(x):
        truth=z[0,prevpose[:,ops[:,(11-pos[i]) if rev[i] else pos[i]]]]
        assert np.array_equal(truth,d['truth'][i])
        y=d['choice'][i]
        assert np.allclose(d['P'][i,np.arange(7),y]*sign[i],(d['P'][i]*sign[i]).max(1))
        prevpose=np.stack([p[ops[j]] for p,j in zip(prevpose,y)])
        assert np.array_equal(prevpose,d['pose'][i])
        sensor=z[:4].T[prevpose].transpose(0,2,1)
        if rev[i]:sensor=sensor[:,:,::-1]
        assert np.array_equal(sensor,d['sensor'][i])
        reg.append((truth*sign[i]).max(1)-truth[np.arange(7),y]*sign[i])
    z,u=ref
    past=np.where(u,z-.5,0)
    avg=past.sum(1)/np.maximum(1,u.sum(1))
    errs=[]
    for i in range(2,len(z)):
        f=np.clip(.5+d['fast']@np.r_[past[i-1,-2:].ravel(),1],0,1)
        s=np.clip(.5+d['slow']@np.r_[avg[i-2],avg[i-1],1],0,1)
        errs.append(((f-z[i,0])**2+(s-z[i].mean(0))**2).mean(1)/2)
    assert np.allclose(np.mean(errs,0),d['probes'][-1])
    cost=np.stack([np.reshape(reg,(3,192,7)).mean(1),(d['flip']!=rev[:,None]).reshape(3,192,7).mean(1),d['probes'][1:]],1)
    assert np.allclose(cost.reshape(-1,7),r['cost'])
    for pair in r['data']:
        for e in pair:
            i=e['i']
            for name in ('P','choice','truth','flip','pose'):assert np.array_equal(e[name],d[name][i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([843,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(np.mean([r['entry'] for r in rows],0))
print(v.mean(0).round(5))
for i in range(9):print(i,a[i,1:,1:3].round(5),np.flatnonzero(d[:,i,2]<=0))
