from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    stream0=stream(k)[:-1].reshape(68,256,32)
    pred=np.load(here/f'pred{k}.npy');votes=np.load(here/f'votes{k}.npy')
    acc=[[] for i in range(4)]
    for t,(x,args) in enumerate(zip(stream(k)[:-1].reshape(68,256,4,8),draws(k))):
        q,h,rand,probe,coin=args
        a,d,u=votes[t];a=a.astype(int)
        for b in range(2):
            due=np.zeros(256)
            for l in [0,1]:
                wait=1+3*l+7*b
                due[wait:]+=((h==l)*(2*q-1)*abs(d[b]))[:-wait]
            assert np.allclose(due,u[b])
        assert not u[2:].any()
        expected=(d+u>0).astype(int)
        expected[3]=rand;expected[4]=np.tile([0,0,1,1],64);expected[5,coin<.25]=rand[coin<.25]
        if t<8:expected[:]=rand
        assert np.array_equal(expected,a)
        if k==0 and t==44:
            net=Learner('Timely')
            for z in range(t):
                mean,v=views(stream0[z])
                b=votes[z,0,0].astype(int);net.learn(mean,v[np.arange(256),b],b)
            b=net.plan(t,*[q,h,rand,coin])[0]
            assert np.array_equal(b,a[0])
            mean,v=views(x.reshape(256,32));seen=v[np.arange(256),b]
            p=net.predict(mean,seen,b,q,h);assert np.allclose(p,pred[t,0,:,0],atol=1e-7)
            qq=q.copy();qq[100:]=1-qq[100:]
            assert np.array_equal(net.plan(t,qq,h,rand,coin)[0][:100],b[:100])
            seen[100:]+=30;mean[100:]+=30
            assert np.allclose(net.predict(mean,seen,b,q,h)[:96],p[:96])
        if t<44:continue
        for l in [0,1]:
            i=t%2*2+l;j=np.flatnonzero(h[4:252]==l)+4
            dest=j+1+3*l;y=x[dest,3*q[j]]
            err=((pred[t][:,j-4]-y[None,:,None])**2).mean(3)
            miss=a[:,dest].T!=q[j,None]
            acc[i].append(np.concatenate([err,miss[None]],0))
            for ex in r['data'][i]:
                if ex['t']==t:
                    g=ex['j'];assert g in j and np.allclose(ex['y'],x[g+1+3*l,3*q[g]])
                    assert np.allclose(ex['p'],pred[t,:,g-4],atol=1e-7) and np.array_equal(ex['later'],a[:,g+1+3*l])
    for i,z in enumerate(acc):
        e=np.concatenate(z,1)
        assert np.allclose(e.mean(1),s[k,i*3:i*3+3],atol=1e-7)
        ex=r['data'][i][1];assert np.isclose(e[0,:,0].max(),np.mean((np.array(ex['p'])[0,0]-ex['y'])**2))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([744,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,s)
pooled=d[:,::3].mean(1)
print(v.mean(0).round(6))
print('verify lower',a[2::3,1:3,1].round(5))
print('pooled',pooled.mean(0),np.quantile(pooled[idx].mean(1),[.025,.975],axis=0))
print('excess upper%',-100*a[::3,3,1]/v[:,::3,3].mean(0))
for i in range(1,6):print(i,np.flatnonzero(pooled[:,i]<=0))

