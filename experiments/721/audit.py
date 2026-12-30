from run import *
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    assert np.allclose(scores[k].mean(1),row['cost'])
    for wi,d in enumerate([8,24]):
        H,cal,w,new,init,blocks=stream(k,d)
        learned=[np.linalg.solve(x.T@x+.01*np.eye(d),x.T@y) for x,y in cal]
        assert np.allclose(H[0].T@H[1],.5*np.eye(d//2))
        net=Net(learned,*init);x,q=test(k,d)
        assert np.allclose(np.linalg.norm(q,axis=1),1)
        X,Y=init;direct=X.T@X
        for stage in range(3):
            if stage:
                for j,u,v,a,b in blocks[32*(stage-1):32*stage]:
                    assert j==stage-1
                    direct=.98*direct+a.T@a
                    net.update(j,u,v,a,b)
            assert np.allclose(net.local.g,direct)
            M=net.models()
            for l,ids in [(0,[0,1]),(2,[]),(3,[0]),(4,[1])]:
                f=M[l];res=.01*f+net.local.g@f-net.local.b
                for j in ids:
                    h=learned[j];t=net.views[j]
                    res+=(t.g@f@h-t.b)@h.T
                assert np.max(abs(res))<1e-8
            assert np.allclose(M[6],(M[3]+M[4])/2)
            for j,h in enumerate(learned):
                assert np.allclose(M[5]@h,net.views[j].fit() if stage>j else M[2]@h)
            z=x@(new if stage else w)
            p=np.stack([x@f for f in M],1)
            err=p-z[:,None]
            l=wi*3+stage
            costs=[np.einsum('nmd,nd->nm',err,q)**2,(err**2).mean(2)]+[((p@h-(z@t)[:,None])**2).mean(2) for h,t in zip(learned,H)]
            assert np.allclose(scores[k,4*l:4*l+4],costs)
            for e in row['data'][l]:
                i=e['i']
                assert np.allclose(e['p'],p[i]) and np.allclose(e['z'],z[i]) and np.allclose(e['out'],p[i]@q[i]) and np.isclose(e['y'],z[i]@q[i])
                for t,h,b in zip(H,learned,e['instruments']):
                    assert np.allclose(b['forecast'],p[i]@h) and np.allclose(b['observed'],z[i]@t)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([721,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
for i in [8,20]:
    print(v.mean(0)[i-4:i+4].round(5))
    print('savings',a[i,:,1:3].round(6))
    print('upper increase',np.quantile((v[:,i+2]-v[:,i-2])[idx].mean(1),.975,0).round(5))
    print('losses',[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,8)])
