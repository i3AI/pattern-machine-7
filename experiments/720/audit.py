from run import *
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    r,a,b,m,test=world(k)
    assert np.array_equal(a[1:],b[1:]) and (a[0].diagonal()!=b[0].diagonal()).sum()==18
    for w in [*a,*b]:
        assert np.unique(w,axis=0).shape[0]==6 and np.all(np.bincount(w.ravel())==36)
    assert (np.triu(m).sum((1,2))==222).all()
    net=Net()
    for _ in range(128):net.learn(batch(r,a,m))
    hgrid=grid(net.units[2]);orig=hgrid.copy()
    units=[[deepcopy(u) for _ in range(7)] for u in net.units[:2]]
    r=np.random.default_rng([720,k])
    for step in range(33):
        if step:
            for i in range(2):
                data=draw(r,b,m,i)
                aa,dd,xx,yy,zz=data
                assert not m[i,*aa.T].any() and not m[i,xx[:,:,0],xx[:,:,1]].any()
                for j,u in enumerate(units[i]):
                    if j==0:
                        prev=u.c.copy()*.8
                        np.add.at(prev,(*aa.T,dd),1)
                        prior=.5*grid(u)[xx[:,:,0],xx[:,:,1]]+.5/36
                        lik=hgrid[:,:,yy].transpose(2,0,1)
                        left=prior[:,0]*np.einsum('nij,nj->ni',lik,prior[:,1])
                        right=prior[:,1]*np.einsum('nij,ni->nj',lik,prior[:,0])
                        for t,vv in enumerate([left,right]):
                            assert (vv.sum(1)>0).all()
                            np.add.at(prev,(*xx[:,t].T,),vv/vv.sum(1,keepdims=True))
                    total=u.c.sum()
                    update(u,hgrid,j,data)
                    assert np.isclose(u.c.sum(),total if j==5 else .8*total+[888,24,888,888,864,0,888][j])
                    if j==0:assert np.allclose(prev,u.c)
        if step not in (0,4,32):continue
        assert np.array_equal(orig,hgrid)
        for i,(x,g) in enumerate(test):
            h=[0,4,32].index(step)*2+i
            t=a if step==0 else b
            z=t[i,x[:,::2],x[:,1::2]]
            assert m[i,x[:,::2],x[:,1::2]].all() and m[2,*z.T].all()
            y=t[2,*z.T]
            p,q=predict(units[i],x,z,hgrid);mid=q[:,0]
            assert np.allclose(p.sum(-1),1) and p.min()>=0
            assert np.allclose(row['metrics'][h]['lower'],((q-E[z][:,None])**2).sum(-1).mean((0,2)))
            assert np.allclose(p[:8,0],np.einsum('bi,bj,ijk->bk',mid[:8,0],mid[:8,1],hgrid))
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
idx=np.random.default_rng([720,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::2].round(5),a[[8,10],:,1].round(5),np.quantile((v[:,10,0]-v[:,2,0])[idx].mean(1),.975))
for i in [8,10]:print([np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,8)])
for i in [2,4,5]:
    z=np.array([r['metrics'][i]['lower'] for r in rows])
    print(z.mean(0).round(5),np.percentile((z-z[:,:1])[idx].mean(1),[2.5,97.5],0).round(5))
print(a[8,:,2])
