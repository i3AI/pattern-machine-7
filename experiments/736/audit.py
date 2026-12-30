from run import *
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    act=np.load(here/f'actions{k}.npy')
    assert np.array_equal(act[:-512],np.load(here.parent/'735'/f'prior{k}.npy'))
    assert np.array_equal(act[-512:],np.load(here.parent/'735'/f'acts{k}.npy')[:,0,0])
    _,u,*_=world(k)
    x,c,g,t,y=menus(k,u)
    r,F,B,delay=kernels(k)
    q=effect(x[:16],u)@F;z=np.zeros_like(q)
    for j in range(40):
        z=z*np.array([.7,.82,.9])+q*(delay==j)
        ans=z@B.T
        assert np.allclose(y[:16,:,j],ans-ans.mean(1,keepdims=True))
    for h,s in enumerate(scores[k]):
        assert np.allclose(row['cost'][h*5:h*5+5],np.vstack([s.mean(1),s[0,c<20].mean(0),s[0,c>=20].mean(0)]))
        val=((y*g[:,None,None,:]).sum(3)*t[:,None]).sum(2)
        assert np.allclose(s[0,:,7],val.max(1)-val[:,0])
        for e in row['data'][h]:
            j=e['j'];out=np.array(e['curve'])@t[j]
            assert np.allclose(out,e['out']) and np.allclose(val[j],e['val'])
            assert np.allclose(val[j].max()-val[j,out.argmax(1)],s[0,j])
            assert np.allclose(((out-val[j])**2).mean(1),s[2,j])
    if k>1:continue
    net,u,raw,p,obs,_=history(k)
    l=Trace(k)
    for n,sample in enumerate(zip(raw,p,obs),1):
        l.update(*sample)
        if n not in (512,len(raw)):continue
        a=p[:n-39].copy();a-=a.mean(0)
        b=np.stack([obs[j:j+40].ravel() for j in range(n-39)]);b-=b.mean(0)
        w,d,path,_=l.pub.fit()
        assert l.pub.n==n-39 and np.allclose((a.T@a+np.eye(18))@w,a.T@b)
        for sel in [slice(None),[1,4,16],[0,1,2]]:
            v=w.reshape(18,40,6)[:,sel].reshape(18,-1)
            vh=np.linalg.svd(a@v,full_matrices=False)[2][:3].T
            basis=np.linalg.qr(v@vh)[0]
            assert np.allclose(basis@basis.T,d(sel)@d(sel).T)
        _,cost,_=evaluate(net,l,k,u)
        assert np.allclose(cost,scores[k,int(n!=512)])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([736,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(6))
for i in [5,9]:
    print(a[i,:,1:3].round(6),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,8)])
