from run import *
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    s=scores[k];order=row['order'];j=order[-1]
    assert np.allclose(s[0,:,:,[1]],s[0,:,:,[6]])
    assert np.allclose(s[0,order[0],:,0],s[0,order[0],:,1])
    assert np.allclose(row['cost'],np.vstack([s[0,j,:16].mean(0),s[1].mean((0,1)),s[1].mean(1),s[0,j].mean(0)]))
    x=data(k)
    for l,cases in enumerate(row['data']):
        v,i=divmod(l,3)
        raw=np.r_[np.zeros(15,int),x[i].ravel()]
        for e in cases:
            pos=v*16384+128*e['t']+e['j']
            assert np.array_equal(e['x'],raw[pos:pos+16])
            y=np.bincount(raw[pos+24:pos+32],minlength=16)/8
            assert np.array_equal(e['y'],y) and np.array_equal(e['future'],raw[pos+24:pos+32])
            assert np.allclose(np.sum(e['p'],1),1) and np.allclose(np.array(e['h'])[:,0],e['p'][4])
    if k>=2:continue
    net=Net()
    for v in range(2):
        for i in order:
            fresh=Ridge(17,1)
            prev=net.sources[i].p.copy()
            for t,b in enumerate(x[i,v]):
                p,h,cache=net.issue(i,b,fresh)
                if t in [0,15,127]:
                    c=b.copy();c[61:]=(c[61:]+1)%16
                    assert np.allclose(net.issue(i,c,fresh)[0][:61],p[:61])
                assert np.allclose(h[0,:,1:],prev[::-1].T)
                assert np.allclose(h[7:,:,7],p[:-7,4])
                prev=cache[2][-7:].copy()
                y=sum(E[b[j:j+112]] for j in range(9,17))/8
                assert np.allclose(((p-y[:,None])**2).sum(2).mean(0),s[v,i,t])
                net.learn(i,b,cache,y)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([722,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(6))
print(a[:2,:,1:3].round(7))
for i in range(6):print(i,np.flatnonzero(d[:,i,1]<=0))
print('other failures',[np.flatnonzero(d[:,0,j]<=0).tolist() for j in range(2,7)])
