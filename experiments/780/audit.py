from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    for j,key in enumerate(['actions','pred','before','next','history','votes','prior']):
        assert np.array_equal(load(f'prefix{j}_'),np.load(here.parent/'769'/f'{key}{k}.npy')[:,0])
    P,E,A,Y,L,C,x=map(load,['pred','est','choice','truth','loss','cost','x'])
    O=np.arange(3,len(x),8);assert np.array_equal(Y,x[O[:,None]+[1,2,4]])
    assert np.allclose(L,((P-Y)**2).mean(2))
    assert np.array_equal(A[:,:5],E.argmax(2)) and np.array_equal(A[:,5],np.random.default_rng([780,k]).integers(3,size=1280))
    assert np.array_equal(A[:,9],L.argmax(1)) and (A[:,6:9]==np.arange(3)).all()
    loss=np.stack([np.where(A!=j,L[:,j,None],0.) for j in range(3)]).sum(0)/2
    assert np.allclose(C,loss)
    D=P.reshape(len(O),-1)
    for i,z in enumerate([D,np.zeros((1280,0)),x[O],P[:,0]]):
        U=np.column_stack([z,np.ones(len(z))])
        for b in [0,1,64,128,150]:
            t=8*b;w=.9**(b-1-np.arange(t)//8)
            q=U[:t]
            B=np.linalg.solve((q.T*w)@q+.5*np.eye(U.shape[1]),(q.T*w)@L[:t])
            assert np.allclose(U[t:t+8]@B,E[t:t+8,i])
            if i==0 and t:assert np.allclose(U[t-1:t+7]@B,E[t:t+8,4])
    for i,(lo,hi) in enumerate([(0,1024),(1024,1280),(512,1024)]):
        assert np.allclose(loss[lo:hi].mean(0),s[k,i]) and np.allclose(L[lo:hi].mean(0),r['raw'][i])
        for o in r['data'][i]:
            a=(o['t']-28163)//8
            assert lo<=a<hi and np.allclose(o['true'],Y[a]) and np.allclose(o['pred'],P[a]) and np.array_equal(o['choices'],A[a])
        assert np.isclose(loss[a,0],loss[lo:hi,0].max())
    if k==0:
        f,x0,q,_=stream(k);assert np.array_equal(x,x0)
        for b in [0,128]:
            t=b*64;x0[t+4:t+8]=1-x0[t+4:t+8]
            p,e,a,*_=suffix(copy.deepcopy(f),x0[:t+64],k)
            assert np.array_equal(p[b*8],P[b*8]) and np.array_equal(a[b*8,:9],A[b*8,:9])
            x0[t+4:t+8]=x[t+4:t+8]
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([780,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6),np.mean([r['raw'] for r in rows],0))
for i in (0,1):
    for j in range(1,9):print(i,j,a[i,j,1:3].round(7),np.flatnonzero(d[:,i,j]<=0))
