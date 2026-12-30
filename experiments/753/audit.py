from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    seq,age,noise,rand=load('time').T
    y=load('truth');p=load('pred');w=load('weights');a=load('actions')
    ref=np.load(here.parent/'751'/f'trace{k}.npy')
    assert np.allclose(ref[:,:4],np.column_stack([seq,age,y[:,0,0],y[:,0,0]+noise]))
    assert np.array_equal(load('practice'),np.load(here.parent/'751'/f'practice{k}.npy'))
    picks=p.argmax(3);picks[:,4,0]=rand
    assert np.array_equal(picks,a)
    R=np.stack([y[:,h].max(1)[:,None]-y[np.arange(len(seq))[:,None],h,a[:,:,h]] for h in range(2)])
    m=((p[:,:,1]-y[:,None,1])**2).mean(2)
    for i,t in enumerate(slices(seq,age)):
        assert np.allclose(s[k,3*i:3*i+3],np.vstack([R[:,t].mean(1),m[t].mean(0)]))
        for o in r['data'][i]:
            j=o['i'];assert t[j] and np.allclose(o['pred'],p[j]) and np.allclose(o['true'],y[j]) and np.array_equal(o['pick'],a[j])
        assert np.isclose(R[0,j,0],R[0,t,0].max())
    if k<2:
        F,C,x,z,Y,_,_,_,_,_=stream(k)
        assert np.allclose(Y,y)
        for l,name in enumerate(names):
            b=Unit(F,C,name if name in ['Window','Persist','Told'] else 'Infer')
            for t in range(len(y)//8):
                j=8*t;J=np.arange(j,j+8)
                q,d,u=b.issue(z[J].reshape(-1,72),t,t>0 and seq[j]!=seq[j-8])
                assert np.allclose((d if l==1 else q).reshape(8,2,4),p[J,l])
                subset=(J,0,a[J,l,0])
                b.learn(z[subset],y[subset]+noise[J],t)
            assert b.cuts==r['cuts'][l]
        for pair in r['data']:
            for o in pair:assert np.allclose(o['x'],x[o['i']]) and np.allclose(o['z'],z[o['i']])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([753,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5),a[[0,1,4,7],:,1:4].round(5))
print('cuts',np.mean([[len(c) for c in r['cuts']] for r in rows],0))
for i,j in [(0,1),(0,2),(0,3),(0,4),(1,4),(4,1),(7,1)]:print(i,j,np.flatnonzero(d[:,i,j]<=0))

