from run import *
from pm7.integrated.r714.unit import reconstruct
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
old=np.load(here.parent/'713/scores.npy')
assert s.shape==old.shape
assert np.allclose(s[...,[0,2,4]],old[...,[1,6,7]],rtol=0,atol=1e-12)
assert np.allclose(s[:,:,:,:64,:,[0,2]],s[:,:,:,:64,:,[1,3]])
for k,row in enumerate(rows):
    Y=streams(k)
    for name,idx in [('cost',slice(64,None)),('full',slice(None)),('early',slice(16))]:
        assert np.allclose(row[name],s[k,:,1,idx].mean(1).reshape(4,8))
    r=np.random.default_rng([714,k,4])
    for i,pair in enumerate(row['data']):
        raw=Y[i][0].reshape(2,-1,4,8)[1]
        for ex in pair:
            t,q=ex['t'],ex['j']
            cur=t*34+q
            assert t>=64
            assert np.allclose(ex['h'],raw[cur,0]) and np.allclose(ex['mean'],raw[cur-16:cur,0].mean(0))
            assert np.allclose(ex['y'],[raw[cur+1,0],raw[cur+4:cur+8,3].mean(0)])
            assert ex['label']==2*i-1 and [len(x) for x in ex['messages']]==[2,2,8,8]
        weights={j:(r.normal(size=(17,8)),r.normal(size=(9,8))) for j in range(63,128)}
        for t in range(64,128):
            for j in (0,3,5,7):
                cur=t*34+j
                last=cur+1
                seq=raw[:last,0].copy()
                seq[1088:-1]=seq[:-1089].copy()
                h4=seq[:last//4*4].reshape(-1,4,8).mean(1)
                h16=h4[:len(h4)//4*4].reshape(-1,4,8).mean(1)
                u=np.r_[1,h16[-1]]@weights[(16*len(h16)-1)//34][1]
                v=np.r_[1,h4[-1],u]@weights[(4*len(h4)-1)//34][0]
                assert np.allclose(v,reconstruct(raw[:,0],last,last,weights,1088))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([714,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print('late',v.mean(0).round(7),'lower',a[:,:,1].round(7))
for j in [0,2]:
    print('channel',j)
    for l in [j+1,4,5,6,7]:
        print('vs',l,'lower',np.quantile((v[:,:,l]-v[:,:,j])[idx].mean(1),.025,axis=0).round(7),'late losses',*[np.flatnonzero(v[:,m,j]>=v[:,m,l]).tolist() for m in (1,3)])
    full=np.array([r['full'] for r in rows])
    print('full lower vs none',np.quantile((full[:,:,4]-full[:,:,j])[idx].mean(1),.025,axis=0))
print('full and early',*[np.mean([r[l] for r in rows],0)[:,[0,2,4,5,6,7]].round(6) for l in ['full','early']])
