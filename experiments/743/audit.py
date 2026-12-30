from run import *
from pm7.integrated.r743.unit import maps
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    rand,coin,probe=draws(k)
    pred=np.load(here/f'pred{k}.npy')
    counts=np.zeros((5,2,2));net=Learner('Explore');shadow=Learner('Explore')
    for t,x in enumerate(stream(k)[:-1].reshape(68,256,4,8)):
        mean=x.mean(1);v=x[:,[0,3]];q=int(44<=t<60)
        act=np.array(r['actions'][t])
        true=v[5:];err=((pred[t]-true[None,:,:,None])**2).mean(-1)
        assert np.allclose(err.mean(1),s[k,t],atol=1e-7)
        for i,b in enumerate(act):
            if t<8 or i==2:assert np.array_equal(b,rand[t])
            elif i in (0,4):
                assert np.array_equal(b[coin[t]<.25],rand[t,coin[t]<.25]) and len(set(b[coin[t]>=.25]))==1
            else:assert len(set(b))==1
            counts[i]+=251 if i==3 else np.bincount(2*b[4:-1]+b[5:],minlength=4).reshape(2,2)
        assert np.array_equal(counts,r['counts'][t])
        a=net.plan(t,q,rand[t],coin[t])
        assert np.array_equal(a,act[0])
        seen=v[np.arange(256),a]
        assert np.allclose(net.predict(mean,seen,a),pred[t,1,:,:,0],atol=1e-7)
        xx=x.copy();xx[np.arange(256),3*(1-a)]+=1;xx[:,1]-=1
        assert np.array_equal(shadow.plan(t,q,rand[t],coin[t]),a)
        shadow.learn(xx.mean(1),xx[np.arange(256),3*a],a)
        net.learn(mean,seen,a)
        assert np.allclose(shadow.m,net.m)
        if 44<=t<48:
            for ex in r['data'][t%2]:
                if ex['t']==t:
                    j=ex['j'];assert np.allclose(ex['p'],pred[t,:,j],atol=1e-7)
                    assert np.allclose(ex['both'],v[j+4]) and np.allclose(ex['y'],true[j])
                    assert np.array_equal(ex['act'],act[:,j+4]) and ex['probe']==probe[t,j+4]
    for i,period in enumerate([[40,42],[41,43],[44,46],[45,47],[60,62,64,66],[61,63,65,67]]):
        assert np.allclose(s[k,period,:,int(i in (2,3))].mean(0),r['cost'][2*i:2*i+2])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([743,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
for i in range(12):
 print(i,v[:,i].mean(0).round(6),a[i,1:,1].round(6),a[i,1:,2].round(6))
 if i in [0,2,4,6,8,10]:print('lost Greedy',np.flatnonzero(d[:,i,1]<=0),'Random',np.flatnonzero(d[:,i,2]<=0))
print('counts 43',np.mean([r['counts'][43] for r in rows],0).round())

