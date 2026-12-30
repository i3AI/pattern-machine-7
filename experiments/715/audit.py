from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
assert s.shape==(12,2,272,2,8) and not s[:,:,:136,1].any()
for k,row in enumerate(rows):
    Y=streams(k)
    assert np.allclose(row['first'],s[k,:,:136,0].mean(1))
    assert np.allclose(row['early'],s[k,:,136:204].mean(1).reshape(4,8))
    assert np.allclose(row['cost'],s[k,:,204:].mean(1).reshape(4,8))
    for i,pair in enumerate(row['data']):
        for ex in pair:
            t,j=ex['t'],ex['j']
            assert t>=204 and j<=120
            x=Y[i][0].reshape(272,128,8)[t]
            assert np.allclose(ex['x'],x[j]) and np.allclose(ex['future'],x[j+1:j+8])
            assert np.allclose(ex['y'],[x[j+1],x[j+4:j+8].mean(0)])
        net=Net(k,i)
        last=np.zeros((64,8))
        for t,x in enumerate(Y[i][0].reshape(272,128,8)[:9]):
            alt=copy.deepcopy(net)
            b=x.copy();b[60:]=1-b[60:]
            z,a,st,p,delay=o=net.issue(x)
            y=np.stack([x[1:122],sum(x[u:u+121] for u in range(4,8))/4],1)
            zz,aa,ss,pp,_=alt.issue(b)
            assert np.allclose(zz[:,:61],z[:,:61]) and np.allclose(p[:60],pp[:60])
            assert np.allclose(st[:,:11],a[0][:,:11])
            assert np.allclose(delay,np.vstack([last,z[0,:64]])@net.frames[0])
            last=z[0,-64:].copy()
            for j in (20,61,100):
                assert np.allclose(z[1,j],x[j-16:j].mean(0)) and np.array_equal(z[3,j],x[j-1])
                assert np.allclose(a[3][j,1:],np.r_[x[j],x[j-1],x[j-4]])
                for u in [0,2,5,6]:
                    assert np.allclose(a[u][j,11:],np.outer(x[j],a[u][j,9:11]).ravel())
                assert np.allclose(st[j,11:],np.outer(x[j],delay[j]).ravel())
                for m in range(2):
                    assert np.allclose(p[j,m,7],st[j]@net.readers[m][0].w)
            if t<5:assert not p[:,1].any()
            net.learn(y,o,t>=4)
            for w in net.frames:assert np.allclose(w.T@w,np.eye(2))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([715,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print('primary',v.mean(0).round(7),'lower',a[:,:,1].round(7))
for i in (1,3):print(i,[(j,np.where(d[:,i,j]<=0)[0].tolist()) for j in range(1,8)])
print('retention margins',a[::2,4,1]+.02*v[:,::2,4].mean(0))
print('early',np.mean([r['early'] for r in rows],0).round(6))
