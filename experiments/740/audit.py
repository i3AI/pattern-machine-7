from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy');weights=[]
for k,r in enumerate(rows):
    _,u,*_=world(k)
    assert np.array_equal(np.load(here/f'practice{k}.npy'),np.load(here.parent/'730'/f'choices{k}.npy')[:len(world(k)[5]),:,0])
    assert np.allclose(s[k].mean(1),r['cost'])
    h,f,a,c,b,x,noise=stream(k);xx,g,t=menus(k);weights.append([])
    if k==0:net=practice(k)[0]
    for mode,z in enumerate([h,f]):
        log=r['logs'][mode];act=log['actions'];tot=np.array(log['totals'])
        x[4096:]=xx[np.arange(1024),act]
        y=generate(effect(x,u),a,c,b,h,z,noise)
        assert np.allclose(y[3968:],log['y'])
        weights[-1].append(log['weights'])
        if k==0:
            p=np.hstack(codes(net,x)[0]);B=Memory(p[:2048],y[:2048]).basis
        for i,w in enumerate(log['weights']):
            n=3968+i*128
            d=(tot[i,:,0]-tot[i,:,1]).reshape(-1,1)
            assert np.isclose(w,np.clip(np.linalg.lstsq(d,(y[n:n+128]-tot[i,:,1]).ravel(),rcond=None)[0][0],0,1))
            if k==0:
                W,C,_=update(p[n-431:n],y[n-431:n],B)
                assert np.allclose(C+sum(p[n-l:n+128-l]@W[:,:,l] for l in range(48)).transpose(1,0,2),tot[i])
        val=np.einsum('nai,ni->na',effect(xx,u)@c,(t@z)*(g@b))
        reg=val.max(1)-val[np.arange(1024),act]
        assert np.allclose(reg,s[k,4*mode:4*mode+4:2,:,0].ravel())
        assert np.array_equal(s[k,4*mode:4*mode+4,:,5],s[k,4*mode:4*mode+4,:,1+mode])
        for block in range(2):
            i=mode*2+block;pair=r['data'][i]
            for o in pair:
                j=o['j'];out=np.array(o['curve'])@t[j];v=val[j]-val[j].mean()
                assert np.allclose(o['x'],xx[j]) and np.allclose(v,o['val']) and np.allclose(o['target']@t[j],v)
                assert np.allclose(out,o['out']) and np.allclose(v.max()-v[out.argmax(1)],s[k,2*i,j%512])
            assert pair[1]['j']==512*block+s[k,2*i,:,0].argmax()
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([740,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
w=np.array(weights)[:,:,4:].mean(2)
print(v.mean(0).round(6),w.mean(0))
for x in [w[:,0]-w[:,1],d[:,2,2],d[:,6,1],d[:,[2,6],3].mean(1),(d[:,[2,6],3]-d[:,[2,6],5]).mean(1),d[:,[2,6],4].mean(1)]:
    print(x.mean(),np.quantile(x[idx].mean(1),[.025,.975]),np.flatnonzero(x<=0))

