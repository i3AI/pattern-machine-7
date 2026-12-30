from run import *
rows=json.loads((here/'results.json').read_text())
def check(a,b,w):
    u=a-a.mean(0)
    z=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])*np.sqrt(len(u)*.01)]),np.vstack([b-b.mean(0),np.zeros_like(w[:-1])]),rcond=None)[0]
    assert np.allclose(z,w[:-1]) and np.allclose(w[-1],b.mean(0)-a.mean(0)@z)
for k,r in enumerate(rows):
    x,m,p=sample864(k)
    for j in range(3):
        c=newcomer(k,j,x[j])
        d=dict(np.load(here/f'raw{k}_{j}.npz'))
        if k==0:
            z=x[j].copy();z[640:,0]=35;z[832:,1]=42
            with np.load(here.parent/f'862/raw{k}_{j}.npz') as w,np.load(here.parent/f'863/raw{k}_{j}_0.npz') as old:
                alt=runnet(z,m[j],c,w['fast'],w['upper'],dict(old))
            assert np.allclose(alt['pred'][:,:,:4],d['pred'][:,:,:4]) and np.allclose(alt['pred'][:,:,5:],d['pred'][:,:,5:])
        target=np.where(m[j,:,0],2*x[j,:,0]-1,0)+.5
        a=d['a'][256:639]
        check(a[:,-8:],target[257:640,0],d['fast'])
        for key,t in [('slow',a@d['basis']),('avg',a@d['pool']),('wide',a)]:check(t,target[257:640].mean(1),d[key])
        check(c[5120:6656],d['b'],d['teacher'])
        assert np.allclose(apply(c[6656:-8],d['teacher']).reshape(-1,32),d['reps'][:,0])
        for l,y in enumerate([x[j,833:,0,0],x[j,833:,0].mean(1)]):
            pred=d['pred'][l];e=((pred-y[:,None])**2).mean(2)
            for i in [0,1,2,3,4,6]:
                h=d['reps'][:,i]
                w=d['fast'] if not l else d['avg' if i==1 else 'wide' if i==6 else 'slow']
                q=h[:,-8:] if not l else h if i==6 else h@d['pool' if i==1 else 'basis']
                assert np.allclose(pred[:,i],np.clip(apply(q,w),0,1))
            assert np.allclose(e.mean(0),r['cost'][2*j+l])
            for a,i in zip(r['data'][2*j+l],[0,e[:,0].argmax()]):
                for key,t in dict(c=c.reshape(-1,8,12)[832+i],reps=d['reps'][i],inputs=d['inputs'][i],pred=pred[i],truth=y[i]).items():assert np.allclose(a[key],t)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([864,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6));print(a[:,:,1].round(6));print(a[:,:,3].astype(int));print([[np.where(x<=0)[0].tolist() for x in d[:,:,i].T] for i in [1,3,5]])
