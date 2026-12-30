from run import *
rows=json.loads((here/'results.json').read_text())
def check(a,y,z,p):
    for i in [0,5,11]:
        q=a[z[:,i]];b=y[z[:,i],i]
        if len(b):
            w=np.linalg.lstsq(np.vstack([q-q.mean(0),np.eye(24)*np.sqrt(.01*len(q))]),np.r_[b-b.mean(),np.zeros(24)],rcond=None)[0]
            assert np.allclose(np.clip((a[-1]-q.mean(0))@w+b.mean(),0,1),p[i])
for k,r in enumerate(rows):
    x,o,m=sample(k);d=dict(np.load(here/f'raw{k}.npz'))
    assert np.array_equal(m.sum(1),np.repeat([8,4,8],24576))
    if k==0:
        alt=np.where(m,x,33.);alt[1152:]=22
        u=online(alt[:1216],m[:1216])
        assert np.allclose(u['p'][:1153],d['p'][:1153])
        assert np.allclose(u['s'][:145],d['s'][:145])
    assert np.allclose(d['p'],d['f']+(d['s'].repeat(8,0)-d['f'])*d['w'].repeat(64,0))
    assert np.array_equal(d['p'][:,3],d['f'][:,2])
    for i in [1088,24704,50176]:
        obs=np.where(m[i-1032:i],x[i-1032:i]-.5,0)
        for j in range(3):
            z=np.where(m[i-1032:i],0,d['p'][i-1032:i,j]-.5)
            a=np.c_[obs,z] if j==0 else np.c_[obs+z*(j==1),np.zeros_like(z)]
            mask=m[i-1024:i]
            check(a[7:],np.vstack([x[i-1024:i],np.zeros(12)]),np.vstack([mask,np.zeros(12,bool)]),d['f'][i,j])
            c=mask.reshape(128,8,12).sum(1)
            y=(x[i-1024:i]*mask).reshape(128,8,12).sum(1)/np.maximum(c,1)
            check(a.reshape(129,8,24).mean(1),np.vstack([y,np.zeros(12)]),np.vstack([c>0,np.zeros(12,bool)]),d['s'][i//8,j])
    for j in range(18):
        i=j//6*24576+o.argsort()[j%6//2]*8192
        h=32 if j%2 else 1;ix=np.arange(i,i+8192,h)
        y=x[i:i+8192].reshape(-1,h,12).mean(1)
        p=d['s'][ix//8] if h>1 else d['p'][ix]
        e=((p-y[:,None])**2).mean(2)
        assert np.allclose(e.mean(0),r['cost'][j])
        for a,t in zip(r['data'][j],[0,e[:,0].argmax()]):
            assert np.allclose(a['pred'],p[t]) and np.allclose(a['truth'],y[t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([876,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(18):
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),np.quantile((v[:,i,[3,4]]-v[:,i,2,None])[idx].mean(1),[.025,.975],0).ravel().round(6))
print('vs direct', [np.where(d[:,i,3]<=0)[0].tolist() for i in range(6,18)])
