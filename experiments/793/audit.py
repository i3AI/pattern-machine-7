from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');recovery=[]
for k,r in enumerate(rows):
    pos,steps,E=env(k);sheets0=sheets(k)
    state=np.load(here/f'state{k}.npy')
    ref=np.full((4,36),36)
    grid={tuple(x):i for i,x in enumerate(pos)}
    for j,g in enumerate(steps):
        for m,z in enumerate(pos):ref[j,m]=grid.get(tuple(z+g),36)
    recovery.append((state==ref).mean((1,2)))
    for l,pred in enumerate(np.load(here/f'raw{k}.npy')):
        a,v,x,p,q,y,src,stay=E[l%2]
        assert (np.diff(a,axis=1)!=0).all() and (p[:,:,0]==p[:,:,1]).all() and (p[:,:,2]==p[:,:,3]).all()
        assert np.isfinite(pred).all() and (pred>=0).all() and (pred<=1).all()
        end=pos+steps[p].sum(2)[:,:,None,:]
        assert np.array_equal(y,sheets0[l%2][np.arange(512,1024)[:,None,None],end[...,0],end[...,1]])
        remaining=pos+np.cumsum(steps[p[:,:,::-1]],2)[:,:,:,None,:]
        assert np.array_equal(stay,((remaining>=4)&(remaining<10)).all((2,4)))
        assert np.array_equal(src<36,((end>=4)&(end<10)).all(3))
        for z,mask in enumerate([None,stay,(src<36)&~stay]):
            if z==0:
                payoff=np.take_along_axis(y,q[:,None,None],2)[:,:,0]
                pick=np.take_along_axis(pred,q[:,None,None,None],3)[:,:,:,0].argmax(2)
                score=payoff.max(1)[:,None]-np.take_along_axis(payoff,pick,1)
                assert np.allclose(score.mean(0),s[k,l*3])
            else:
                e=(pred-y[:,None])**2
                assert np.allclose(e.transpose(1,0,2,3)[:,mask].mean(1),s[k,l*3+z])
                score=(e*mask[:,None]).sum((2,3))/np.maximum(1,mask.sum((1,2)))[:,None]
            for b,obs in enumerate(r['data'][l*3+z]):
                i=obs['t'];h=obs['q']
                if b:assert i==score[:,0].argmax()
                assert np.array_equal(x[i],obs['x']) and np.array_equal(pred[i,:,:,h],obs['pred']) and np.array_equal(y[i,:,h],obs['true'])
                if z:assert np.array_equal(mask[i,:,h],obs['ok'])
print(np.array(recovery))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([793,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5));print(a[::3,1:,1].round(5))
for i in range(0,12,3):print(i,[np.flatnonzero(d[:,i,j]<=0) for j in [1,3,4]],a[i+2,5,1:3])
print('ink change',np.quantile((v[:,6,0]-v[:,0,0])[idx].mean(1),[.025,.975]))
