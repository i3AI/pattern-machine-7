from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
ids=[]
for k,r in enumerate(rows):
    raw,num=source(k);ids.extend(num)
    x=np.repeat(raw,np.repeat([1,1,2,2,1],4480),axis=0)
    p=np.load(here/f'p{k}.npy');m=np.load(here/f'm{k}.npy')
    assert (m.reshape(-1,64,7).sum(1)==[16]*6+[64]).all() and (m[:,0]==m[:,5]).all()
    assert (m[:,1]==(np.arange(len(x))%4==0)).all()
    assert ((0<=p)&(p<=1)).all()
    t=0
    for l,step in enumerate([1,1,2,2,1]):
        t+=4480*step
        for j,h in enumerate([1,4]):
            I=np.arange(t-2240*step+step-1,t-h,step)
            e=np.square(p[I,j]-x[I+h,None]).mean(-1)
            assert np.allclose(e.mean(0),s[k,l*2+j])
            for a,i in zip(r['data'][l*2+j],[I[0],I[e[:,0].argmax()]]):
                assert i==a['t'] and np.array_equal(p[i,j],a['pred']) and np.array_equal(x[i+h],a['true'])
                for q in range(7):
                    z=np.flatnonzero(m[:i+1,q])[-1]
                    assert i-z==a['age'][q] and np.array_equal(x[z]*(q!=5),a['held'][q])
assert len(set(ids))==12*960
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([781,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5));print(a[:,1:,1].round(5))
for j in [1,4,5]:print(j,[np.flatnonzero(d[:,i,j]<=0).tolist() for i in range(10)])
