from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    for off,n in [(0,36),(9,72)]:
        x,m,p,links=source(k,n)
        for g,t in enumerate(times):
            lane=p[int(t>6144)]//12
            d=dict(np.load(here/f'raw{k}_{n}_{t}.npz'))
            assert np.all(lane[d['anchors']]==np.arange(n//12))
            for j,l in enumerate([0,2,3]):
                w=np.zeros((n,n))
                w[np.arange(n)[:,None],links[t//256,j,:,:4]]=.25
                assert np.array_equal(sum(np.linalg.matrix_power(w,h) for h in range(1,5)),d['sim'][l])
                if j==0:assert np.array_equal(w,d['sim'][1])
            for i in range(3):
                pos=off+g*3+i
                sites=np.where(lane%3==i)[0]
                a=d['anchors'];s=d['sim'][:,sites][:,:,a].transpose(2,1,0,3)
                right=lane[sites,None]==np.arange(n//12)
                free=(a[:,None]!=sites[None,:,None]).all(2)
                assert (free.sum(1)==11*n//36).all()
                for b,key in [(s,'cost'),(np.where(lane[sites,None,None]%3==np.arange(n//12)%3,s,-1),'same')]:
                    mask=b==np.max(b,axis=3,keepdims=True)
                    e=1-(mask*right[None,:,None]).sum(3)/mask.sum(3)
                    assert np.allclose(e[free].mean(0),r[key][pos])
                for sample in r['data'][pos]:
                    h=sample['i'];q=sample['anchor']
                    assert h not in q and lane[h]==sample['truth']
                    assert np.allclose(sample['pred'],d['sim'][:,h,q])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([884,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
u=np.array([r['same'] for r in rows])
for i in range(18):
 print(i,v[:,i].mean(0).round(3),a[i,1:,1].round(3),np.where(d[:,i,1]<=0)[0])
print('within type accuracy, lower',1-u[:,9:,0].mean(0),1-np.quantile(u[:,9:,0][idx].mean(1),.975,0))
