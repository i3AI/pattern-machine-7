from run import *
import pickle
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    assert np.array_equal(np.load(here/f'train{k}.npy'),np.load(here.parent/'731'/f'actions{k}.npy')[:,:,0])
    picks=np.load(here/f'acts{k}.npy');s=scores[k]
    assert np.allclose(row['cost'],np.vstack([s.mean((0,2)),s[0].mean(1)]))
    _,(a,m,b),*_=world(k);r=np.random.default_rng([732,k])
    state=np.repeat(r.normal(size=(256,1,6)),8,axis=1)
    if k==0:
        net,params,_=train(k);old=pickle.dumps(net)
        assert np.array_equal(trial(k,net,params)[0],s)
        assert pickle.dumps(net)==old
    for t in range(16):
        x=r.normal(size=(256,8,12));g=r.normal(size=(256,6));g/=np.linalg.norm(g,axis=1,keepdims=True)
        z=(abs(x@a)-np.sqrt(2/np.pi))@m/np.sqrt(1-2/np.pi)
        v=.84*state[:,:,None,3:]-.18*state[:,:,None,:3]+.5*np.tanh(z@b)[:,None]
        pos=state[:,:,None,:3]+v
        hh=np.linalg.matrix_power(np.array([[.82,.84],[-.18,.84]]),3)
        y=np.concatenate([hh[j,0]*pos+hh[j,1]*v for j in range(2)],-1)
        val=np.einsum('nmij,nj->nmi',y,g)
        pick=picks[t]
        assert (pick[:,7]==0).all()
        assert np.allclose(val.max(2)-val[np.arange(256)[:,None],np.arange(8),pick],s[t,0])
        for e in row['data']:
            if e['t']!=t:continue
            j=e['j'];p=np.array(e['p'])
            assert np.array_equal((p@g[j]).argmax(1),pick[j])
            assert np.allclose(((p-y[j])**2).mean((1,2)),s[t,1,j])
            for key,u in dict(state=state,x=x,y=y,motor=z,g=g,pick=pick,loss=s[t,0]).items():assert np.allclose(e[key],u[j])
        state=y[np.arange(256)[:,None],np.arange(8),pick]
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([732,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(6),a[0,:,1:3].round(5),a[2,7,1:3])
print([np.flatnonzero(d[:,0,j]<=0).tolist() for j in range(1,8)])
print([r['roles'] for r in rows])
