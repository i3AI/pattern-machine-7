from run import *
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    r,a,b,m,law,test=world(k)
    assert np.array_equal(a%3,b%3) and np.array_equal(a[1],b[1]) and (a!=b).sum()==12
    assert (sign(a)[a!=b]==-sign(b)[a!=b]).all() and np.triu(m).sum()==222
    net=Net(k);counts=np.zeros((2,36,36,6))
    for step in range(161):
        if step:
            data=batch(r,b if step>128 else a,m,law,step>128)
            assert all(not m[x[:,:-1],x[:,1:]].any() for _,x,*_ in data)
            net.learn(data)
            c,x,y,_=data[1];counts*=.8
            np.add.at(counts,(c,*x.T,y),1)
        if step not in (128,132,160):continue
        if step==128:upper=[w.c.copy() for w in net.high];old=[w.links() for w in net.low]
        assert all(np.array_equal(w.c,t) for w,t in zip(net.high,upper))
        for i,(x,g) in enumerate(test):
            h=[128,132,160].index(step)*2+i
            assert m[x[:,:-1],x[:,1:]].all()
            u=(a if step==128 else b)[i,x].reshape(-1,2,2)
            bit=np.array([1,1,0,-1,-1,0])[u].prod(2)
            low=u.sum(2)%3
            z=np.stack([(low==j%3)*(1+bit*(1 if j>=3 else -1))/2 for j in range(6)],2)
            target=np.zeros((4096,6))
            for ii,jj in np.ndindex(6,6):target[:,law[ii,jj]]+=z[:,0,ii]*z[:,1,jj]
            p,mid,q=net.issue(np.full(len(x),i),x,z,old)
            assert np.allclose(p.sum(-1),1) and p.min()>=-1e-12
            val=(target.reshape(512,8,6)*g[:,None]).sum(-1)
            pick=(p.reshape(512,8,8,6)*g[:,None,None,:]).sum(-1).argmax(1)
            loss=val.max(1)[:,None]-val[np.arange(512)[:,None],pick]
            err=((p-.88*target[:,None]-.02)**2).sum(-1).reshape(512,8,8).mean(1)
            assert np.allclose(scores[k,2*h:2*h+2],[loss,err])
            assert np.allclose(counts[i],net.low[i].c)
            assert np.allclose(q[:,1],1/6) and np.allclose(p[:,7],1/6) and np.allclose(q[:,5],np.roll(mid,1,2))
            assert np.allclose(row['metrics'][h]['pair'],((q-z[:,None])**2).sum(-1).mean((0,2)))
            if not row['metrics'][h]['missing'][0]:
                raw=upper[0]/upper[0].sum(2,keepdims=True)
                assert np.allclose(p[:,0],np.einsum('ni,nj,ijk->nk',mid[:,0],mid[:,1],raw))
            # assert np.isclose(row['metrics'][h]['mse'],((mid[:,:,3:].sum(2)*2-1-bit)[bit!=0]**2).mean())
            for ex in row['data'][h]:
                j=ex['j'];sl=slice(8*j,8*j+8)
                for key,y in dict(x=x,p=p,z=z,y=target,single=q,mid=mid).items():assert np.allclose(ex[key],y[sl])
                assert np.array_equal(ex['pick'],pick[j]) and np.allclose(ex['regret'],loss[j])
    assert np.allclose(scores[k].mean(1),row['cost'])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([718,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::2].round(5),a[[8,10],:,1].round(5),np.quantile((v[:,10,0]-v[:,2,0])[idx].mean(1),.975))
for i in [8,10]:print([np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,8)])
for i in range(6):
    z=np.array([r['metrics'][i]['pair'] for r in rows])
    print(z.mean(0).round(5),np.sum(z[:,0]<z[:,1]),np.max([r['metrics'][i]['missing'] for r in rows],0))
print(a[[8,10],:,2])
