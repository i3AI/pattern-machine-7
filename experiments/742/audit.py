from run import *
from pm7.integrated.r742.unit import *
from pm7.integrated.r741.unit import conditional,Unit,fit,center
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    saved=np.load(here/f'pred{k}.npy')
    assert np.allclose(r['cost'],s[k].mean(1))
    for o in range(2):
        seq,masks=schedule(k,o)
        assert np.array_equal(seq[32:],stream(k)[:-1].reshape(34,2,256,32)[12:24,o])
        net=Bank()
        for t,x in enumerate(seq):
            if t:
                p,c=net.predict(x,masks[t])
                y=np.column_stack((x[4:-1],x[5:],x[5:,:8]))
                err=((p-y[:,None])**2).transpose(0,2,1)
                e=np.stack([err[:,:32][np.repeat(~masks[t],8,1)].reshape(251,16,7).mean(1),err[:,32:64].mean(1),err[:,64:].mean(1)])
                assert np.allclose(e.mean(1),r['loss'][o][t-1])
                if 28<=t<=35:
                    i=2*o+(t-28)//4
                    assert np.allclose(saved[o*8+t-28],p)
                    assert np.allclose(e,s[k,3*i:3*i+3,(t%4)*251:(t%4+1)*251])
                    for a in r['data'][i]:
                        j=a['j']
                        if a['t']==t:
                            assert np.allclose(a['y'],y[j]) and np.allclose(a['p'],p[j]) and np.allclose(a['inputs'],c[j])
                            assert np.array_equal(a['mask'],masks[t,j]) and np.allclose(a['past'],x[j:j+4])
                    a=r['data'][i][1]
                    assert s[k,3*i,:,0].argmax()==251*(a['t']%4)+a['j']
                if t==32:
                    E=net.old
                    assert np.linalg.matrix_rank(E)==8
                    R=np.linalg.qr(np.random.default_rng([742,k,o,9]).normal(size=(8,8)))[0]
                    M=transfer(net.m[3],x,E,E@R)
                    assert np.max(abs(issue(M,E@R,x,masks[t])[0]-p[:,3]))<1e-7
                    xx=x.copy();xx[50:]=111
                    assert np.allclose(net.predict(xx,masks[t])[0][:46],p[:46])
                    if k==0:
                        X=np.vstack([a[:-1] for a in seq[:t]]);Y=np.vstack([a[1:] for a in seq[:t]])
                        low=Unit(X,Y)
                        assert np.allclose((X@E)@(E.T),X@low.w@low.axes@low.axes.T@low.w.T)
                        H=np.vstack([np.column_stack([a[j:j+251]@E for j in range(4)]) for a in seq[:t]])
                        Y=np.vstack([np.column_stack([a[4:-1],a[5:]]) for a in seq[:t]])
                        w=fit(H,Y[:,:32]@E)
                        h=np.column_stack([x[j:j+251]@E for j in range(4)])
                        prior,S=conditional(center(H)@w,Y,(h-H.mean(0))@w)
                        assert np.allclose(observe(prior,S,x[4:-1],masks[t]),p[:,3,:64])
            net.learn(x)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([742,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print('excess upper vs replay',(-100*a[:,3,1]/v[:,:,3].mean(0)).round(3))
for i in [0,3,6,9]:
 print(i,v[:,i].mean(0).round(7),a[i,:,1].round(7),a[i,:,3].astype(int))
 for j in range(1,7):
    if 0<a[i,j,3]<12:print(j,np.flatnonzero(d[:,i,j]<=0))

