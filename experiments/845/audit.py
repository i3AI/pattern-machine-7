from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    ops,x,m,pos,sign,order,rev,ref,visit=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    assert (m.sum(2)==6).all()
    assert (x.sum((1,2))==96).all()
    with np.load(here.parent/f'844/raw{k}.npz') as old:
        prevpose=np.tile(old['pose'][-1,4],(6,1))
        assert np.allclose(d['F'][0],np.clip(.5+old['fast'][4,:,:,0]@np.r_[old['tail'][4].ravel(),1],0,1))
        assert np.all(d['oldflip'][0]==old['flip'][-1,4])
        if k==0:
            alt=observe(old,ops,x[:256],m[:256],pos,sign,order,rev,ref,visit[:256])
            assert np.array_equal(alt['P'],d['P'][:256])
            assert np.allclose(alt['probes'],d['probes'][:3])
    assert np.array_equal(d['nxt'][:-1,:5],d['sel'][1:,:5])
    assert np.array_equal(d['nxt'][:,0],d['err'][:,0].argmin(1))
    assert np.array_equal(visit%2,d['sel'][:,5])
    cent=np.zeros((2,12))
    for i,b in enumerate(d['mean'][:,1]):
        j=i if i<2 else np.linalg.norm(cent-b,axis=1).argmin()
        assert d['nxt'][i,1]==j
        cent[j]+=(1 if i<2 else .05)*(b-cent[j])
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
            err=[]
            for l in range(2):
                weights=d['fast'][0,l]
                buf=t[i-2:i].reshape(-1,12)
                f=np.stack([np.clip(.5+weights@np.r_[buf[q-2:q].ravel(),1],0,1) for q in range(16,32)])
                s=np.clip(.5+d['slow'][0,l]@np.r_[np.zeros(12),h[i-2],1],0,1)
                seen=u[i-1].any(0)
                err.append(((f-z[i-1])[u[i-1]]**2).mean()+((s-.5-h[i-1])[seen]**2).mean())
            sel=[np.argmin(err),np.linalg.norm(cent-h[i-1],axis=1).argmin(),i%2,0,0,j]
            f=np.clip(.5+d['fast'][np.arange(6),sel]@np.r_[t[i-1,-2:].ravel(),1],0,1)
            s=np.clip(.5+d['slow'][np.arange(6),sel]@np.r_[h[i-2:i].ravel(),1],0,1)
            errs.append(((f-z[i,0])**2+(s-z[i].mean(0))**2).mean(1)/2)
        assert np.allclose(np.mean(errs,0),d['probes'][-1,j])
        for i,e in enumerate([reg,d['flip']!=rev[:,None]]):
            assert np.allclose(np.array(e)[(visit>=4)&(visit%2==j)].mean(0),r['cost'][4*j+i])
        assert np.allclose(d['probes'][5+j::2].mean(0)[[j,1-j]],r['cost'][4*j+2:4*j+4])
    for pair in r['data']:
        for e in pair:
            i=e['i']
            for name in ('P','choice','truth','flip','pose'):assert np.array_equal(e[name],d[name][i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([845,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(np.mean([r['entry'] for r in rows],0))
print(v.mean(0).round(5))
for i in range(8):print(i,a[i,1:,1:3].round(5),np.flatnonzero(d[:,i,3]<=0))
routing=np.array([r['routing'] for r in rows])
print(routing[:,:,:2].transpose(2,0,1).round(2))
for i in [3,7]:
    diff=v[:,i]-v[:,i,1:2]
    print(i,'Sensory savings intervals',np.quantile(diff[idx].mean(1),[.025,.975],axis=0))

