from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
assert np.array_equal(s[:,:2],s[:,8:10])
for k,r in enumerate(rows):
    _,u,*_=world(k)
    assert np.array_equal(np.load(here/f'practice{k}.npy'),np.load(here.parent/'730'/f'choices{k}.npy')[:len(world(k)[5]),:,0])
    assert np.allclose(s[k].mean(1),r['cost'])
    h,f,a,c,b,x,noise=stream(k);e=effect(x,u)
    for z in [h,f]:
        y=noise.copy()
        for l in range(48):y[l:]+=np.vstack([e[:4096]@a*h[l],e[4096:]@c*z[l]])[:len(y)-l]@b.T
        assert np.allclose(y,generate(e,a,c,b,h,z,noise))
    xx,g,t=menus(k)
    for i,pair in enumerate(r['data']):
        for o in pair:
            j=o['j'];assert np.allclose(xx[j],o['x'])
            law=a if i%4==0 else c
            shape=h if i<5 else f
            tr=np.stack([((effect(xx[j],u)@law)*l)@(b.T@g[j]) for l in shape],1)
            assert np.allclose(tr-tr.mean(0),o['target'])
            val=np.array(o['target'])@t[j];out=np.array(o['curve'])@t[j]
            assert np.allclose(out,o['out']) and np.allclose(val,o['val'])
            assert np.allclose(val.max()-val[out.argmax(1)],s[k,i*2,j])
        assert pair[1]['j']==s[k,i*2,:,0].argmax()
    if k<2:
        net=practice(k)[0];p=np.hstack(codes(net,x)[0]);q=np.concatenate(codes(net,xx[0])[0],-1)
        B=np.array(r['basis']);assert np.allclose(B@B.T,np.eye(6))
        X=sum(p[4224-l:4608-l,:,None]*B[:,l] for l in range(48)).reshape(384,-1)
        X-=X.mean(0);Y=y[4224:4608];Y=Y-Y.mean(0)
        W=np.linalg.solve(X.T@X+np.eye(108),X.T@Y)
        assert np.allclose((q-q.mean(0))@(W@g[0]).reshape(18,6)@B,r['data'][6][0]['curve'][0])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([739,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::2].round(5),a[[4,12],:,1:3].round(5))
for j in range(1,8):print(j,np.flatnonzero(d[:,4,j]<=0))
print(np.quantile((d[:,4,5]-d[:,12,5])[idx].mean(1),[.025,.975]))

