from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    ops,x,m,pos,sign,order,rev,ref=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    assert (m.sum(2)==6).all()
    assert (x.sum((1,2))==96).all()
    with np.load(here.parent/f'843/raw{k}.npz') as old:
        prevpose=np.tile(old['pose'][-1,0],(6,1))
        assert np.allclose(d['F'][0],np.clip(.5+old['fast'][0]@np.r_[old['tail'][0].ravel(),1],0,1))
        assert np.all(d['oldflip'][0]==old['flip'][-1,0])
        if k==0:
            alt=observe(old,ops,x[:256],m[:256],pos,sign,order,rev,ref)
            assert np.array_equal(alt['P'],d['P'][:256])
            assert np.allclose(alt['probes'],d['probes'][:3])
            c=contexts(d['last'][0],0,0);b=contexts(d['last'][1],1,0)
            q=np.ones((6,25));e=np.ones((6,12))
            w=expand(old['fast'][0]);before=read(w,b);fit(w,q,e,c)
            assert np.allclose((read(w,b)-before)[:,0,0],(b*c).sum(1)*.35/26*[1,1,1,1,.5,1])
    reg=[]
    for i,z in enumerate(x):
        truth=z[0,prevpose[:,ops[:,(11-pos[i]) if rev[i] else pos[i]]]]
        assert np.array_equal(truth,d['truth'][i])
        y=d['choice'][i]
        assert np.allclose(d['P'][i,np.arange(6),y]*sign[i],(d['P'][i]*sign[i]).max(1))
        prevpose=np.stack([p[ops[j]] for p,j in zip(prevpose,y)])
        assert np.array_equal(prevpose,d['pose'][i])
        sensor=z[:4].T[prevpose].transpose(0,2,1)
        if rev[i]:sensor=sensor[:,:,::-1]
        assert np.array_equal(sensor,d['sensor'][i])
        reg.append((truth*sign[i]).max(1)-truth[np.arange(6),y]*sign[i])
    for j,(z,u) in enumerate(ref):
        assert not set(x.reshape(-1,192).tobytes()[i:i+1536] for i in range(0,x.nbytes,1536)).intersection(y.tobytes() for y in z)
        t=np.where(u,z-.5,0.)
        h=t.sum(1)/np.maximum(1,u.sum(1))
        errs=[]
        for i in range(2,len(z)):
            c=contexts(np.tile(h[i-1],(6,1)),i,j)
            def calc(name,q):return np.clip(.5+(d[name]*c[:,None,None]).sum(3)@q,0,1)
            f=calc('fast',np.r_[t[i-1,-2:].ravel(),1])
            s=calc('slow',np.r_[h[i-2:i].ravel(),1])
            errs.append(((f-z[i,0])**2+(s-z[i].mean(0))**2).mean(1)/2)
        assert np.allclose(np.mean(errs,0),d['probes'][-1,j])
        for i,e in enumerate([reg,d['flip']!=rev[:,None]]):
            assert np.allclose(np.reshape(e,(8,128,6))[4+j::2].mean((0,1)),r['cost'][4*j+i])
        assert np.allclose(d['probes'][5+j::2].mean(0)[[j,1-j]],r['cost'][4*j+2:4*j+4])
    for pair in r['data']:
        for e in pair:
            i=e['i']
            for name in ('P','choice','truth','flip','pose'):assert np.array_equal(e[name],d[name][i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([844,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(np.mean([r['entry'] for r in rows],0))
print(v.mean(0).round(5))
for i in range(8):print(i,a[i,1:,1:3].round(5),np.flatnonzero(d[:,i,3]<=0))
