from run import *
rows=json.loads((here/'results.json').read_text())
def check(a,y,z,p):
    for i in [0,5,11]:
        q=a[z[:,i]];b=y[z[:,i],i]
        if len(b):
            w=np.linalg.lstsq(np.vstack([q-q.mean(0),np.eye(24)*np.sqrt(.01*len(q))]),np.r_[b-b.mean(),np.zeros(24)],rcond=None)[0]
            assert np.allclose(np.clip((a[-1]-q.mean(0))@w+b.mean(),0,1),p[i])
for k,r in enumerate(rows):
    x,o,m,g=sample(k);d=dict(np.load(here/f'raw{k}.npz'))
    assert np.array_equal((g<=0).reshape(-1,128).sum(1),np.full(576,8))
    assert not m[g<=0].any() and (m[g>0].sum(1)>=4).all()
    if k==0:
        z=np.where(m,x,88.);z[1152:]=50
        assert np.allclose(online(z[:1216],m[:1216])['p'][:1153],d['p'][:1153])
    assert np.allclose(d['p'][:,[0,1,3]],d['f']+d['w'].repeat(64,0)*(d['s'].repeat(8,0)-d['f']))
    assert np.array_equal(d['p'][:,2],d['f'][:,1])
    for i in [1088,24704,50176]:
        mask=m[i-1024:i];y=x[i-1024:i]
        for j,model in enumerate([0,2,3,4]):
            z=np.where(m[i-1032:i],x[i-1032:i],d['p'][i-1032:i,model])-.5
            h=z.reshape(129,8,12).mean(1)
            a=np.c_[z[7:],h.repeat(8,0)[:1025] if j==3 else z[7:]*0]
            check(a,np.vstack([y,np.zeros(12)]),np.vstack([mask,np.zeros(12,bool)]),d['f'][i,j] if j<3 else d['p'][i,4])
            if j<2:
                count=mask.reshape(128,8,12).sum(1)
                v=(y*mask).reshape(128,8,12).sum(1)/np.maximum(count,1)
                check(np.c_[h,h*0],np.vstack([v,np.zeros(12)]),np.vstack([count>0,np.zeros(12,bool)]),d['s'][i//8,j])
    for j in range(9):
        ix=np.where((o[(np.arange(len(x))//8192)%3]==j//3)&(g==j%3))[0]
        e=((d['p'][ix]-x[ix,None])**2).mean(2)
        assert np.allclose(e.mean(0),r['cost'][j]) and np.allclose(e.reshape(3,-1,5).mean(1),r['separate'][j])
        for a,t in zip(r['data'][j],[0,e[:,0].argmax()]):
            assert np.allclose(a['pred'],d['p'][ix[t]]) and np.allclose(a['truth'],x[ix[t]])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([877,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(9):
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),a[i,2,2].round(6),np.quantile((v[:,i,2:]-v[:,i,1,None])[idx].mean(1),[.025,.975],0).ravel().round(6))
 if i%3==0:print([np.where(d[:,i,j]<=0)[0].tolist() for j in range(1,5)])
