from run import *
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    r,a,b,m,test=world(k)
    assert np.array_equal(a[1:],b[1:]) and (a[0].diagonal()!=b[0].diagonal()).sum()==18
    for w in [*a,*b]:
        assert np.unique(w,axis=0).shape[0]==6 and np.all(np.bincount(w.ravel())==36)
    assert (np.triu(m).sum((1,2))==222).all()
    net=Net();counts=np.zeros((3,36,36,36))
    for step in range(1,161):
        data=batch(r,a if step<=128 else b[:2],m)
        for j,(x,y) in enumerate(data):
            assert not m[j,*x.T].any()
            counts[j]*=.8
            counts[j]+=np.bincount(1296*x[:,0]+36*x[:,1]+y,minlength=36**3).reshape(36,36,36)
        net.learn(data)
        if step not in (128,132,160):continue
        if step==128:old=[w.links() for w in net.units]
        assert np.allclose(counts,[w.c for w in net.units])
        for i,(x,g) in enumerate(test):
            h=[128,132,160].index(step)*2+i
            assert m[i,x[:,::2],x[:,1::2]].all()
            for t in (b,a) if step==128 else (b,):
                z=t[i,x[:,::2],x[:,1::2]]
                assert m[2,*z.T].all()
            y=t[2,*z.T]
            p,mid,top=net.issue(i,x,z,old)
            assert np.allclose(p.sum(-1),1) and p.min()>=0 and np.allclose(net.units[2].grid(1,None)[z[:,0],z[:,1]],1/36)
            grid=net.units[2].grid(0,net.units[2].links())
            assert np.allclose(p[:8,0],np.einsum('bi,bj,ijk->bk',mid[:8,0],mid[:8,1],grid))
            val=g[np.arange(512)[:,None],y.reshape(512,8)]
            pick=(p.reshape(512,8,8,36)*g[:,None,None,:]).sum(-1).argmax(1)
            loss=val.max(1)[:,None]-val[np.arange(512)[:,None],pick]
            err=((p-E[y][:,None])**2).sum(-1).reshape(512,8,8).mean(1)
            assert np.allclose(scores[k,2*h:2*h+2],[loss,err])
            for ex in row['data'][h]:
                j=ex['j'];sl=slice(8*j,8*j+8)
                for key,u in dict(x=x,p=p,z=z,y=y,mid=mid).items():assert np.allclose(ex[key],u[sl])
                assert np.array_equal(ex['pick'],pick[j]) and np.allclose(ex['regret'],loss[j])
    assert np.allclose(scores[k].mean(1),row['cost'])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([719,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::2].round(5),a[[8,10],:,1].round(5),np.quantile((v[:,10,0]-v[:,2,0])[idx].mean(1),.975))
for i in [8,10]:print([np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,8)])
for i in range(6):
    z=np.array([[r['metrics'][i][key] for key in ['lower','upper']] for r in rows])
    print(z.mean(0).round(5),(z<35/36).sum(0))
print(a[[8,10],:,2])
