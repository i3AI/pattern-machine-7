from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
assert s.shape==(12,2,2,128,2,8)
assert np.allclose(s[:,:,0,:,0,:4],s[:,:,0,:,0,0,None]) and not s[:,:,0,:,1].any()
for k,row in enumerate(rows):
    Y=streams(k)
    assert np.allclose(row['first'],s[k,:,0,:,0].mean(1))
    for name,idx in [('cost',slice(None)),('early',slice(16)),('late',slice(64,None))]:
        assert np.allclose(row[name],s[k,:,1,idx].mean(1).reshape(4,8))
    assert 0<=np.min(row['distance']) and 0<np.max(row['distance'])<=1.000001
    for i,pair in enumerate(row['data']):
        for ex in pair:
            q=ex['j'];b=Y[i][0].reshape(2,128,34,4,8)[1,ex['t']]
            assert np.allclose(ex['y'],[b[q+1,0],b[q+4:q+8,3].mean(0)])
            assert list(map(len,ex['messages']))==[2]*6+[8,0]
            assert np.allclose(ex['z'],ex['messages'][6])
    model=Net(k)
    cross=np.zeros((3,8,8))
    for t,b in enumerate(Y[0][0].reshape(-1,34,4,8)[:25]):
        h,_,_,z=b.transpose(1,0,2)
        twin=copy.deepcopy(model)
        fake=h.copy();fake[6:]=-fake[6:]
        u,x,p=offer=model.issue(h)
        assert np.allclose(twin.issue(fake)[2][:6],p[:6])
        for j,frame in enumerate(model.frames):
            assert np.allclose(frame.T@frame,np.eye(frame.shape[1]))
            assert np.allclose(x[j],np.c_[np.ones(34),h,u@frame])
        y=np.stack([h[1:28],sum(z[l:l+27] for l in range(4,8))/4],1)
        a=y.copy();a[:8]*=-1
        if t<10:a[:,1]=1-a[:,1]
        twin=copy.deepcopy(model)
        model.learn(h,y,offer,t>=10)
        twin.learn(h,a,offer,t>=10)
        assert np.allclose(model.cross,twin.cross)
        for l,r in zip(model.frames,twin.frames):assert np.allclose(l,r)
        cross*=.95
        for j in range(8,27):
            e=y[j]-p[j,:,-1]
            cross[0]+=np.outer(u[j],e[0])
            if t>=10:cross[1]+=np.outer(u[j],e[1])
        assert np.allclose(cross[:2],model.cross[:2])
        m=sum(v@v.T for v in cross[:2])
        w=model.frames[0]
        assert np.isclose(np.trace(w.T@m@w),np.linalg.eigvalsh(m)[-2:].sum())
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([713,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(7))
print('lower',a[:,:,1].round(7))
print('upper excess over full',-a[:,6,1],'retention',a[::2,1,1]+.02*v[:,::2,1].mean(0))
for i in range(4):print(i,[(j,np.flatnonzero(d[:,i,j]<=0).tolist()) for j in [1,3,4,5,7]])
print('distances',np.array([r['distance'] for r in rows]).mean((0,2)))
print('early late',*[s[:,:,1,t].mean((0,2)).reshape(4,8)[:,[0,1,6,7]].round(6) for t in [slice(16),slice(64,None)]])
