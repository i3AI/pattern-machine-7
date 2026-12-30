from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    for j,key in enumerate(['actions','pred','before','next','history','votes','prior']):
        assert np.array_equal(load(f'prefix{j}_'),np.load(here.parent/'769'/f'{key}{k}.npy')[:,0])
    A,P,B,N,H,S,L,x,q=[load(key) for key in ['actions','pred','before','next','history','state','prior','x','q']]
    assert np.array_equal(q,np.random.default_rng([770,k]).random((2560,16)).argsort(1))
    assert (np.diff(np.sort(A,2),axis=2)>0).all() and (A[:,:,:,None]==q[::2,None,None,8:]).any(3).all()
    assert np.array_equal(np.take_along_axis(H,A,2),np.take_along_axis(x[3::8,None],A,2))
    S=S.reshape(-1,32,5,16).transpose(0,2,1,3)
    assert np.allclose(S[:,4],S[0,4])
    for i,(lo,hi) in enumerate([(0,512),(512,1024),(0,1024),(1024,1280)]):
        for j in range(2):
            out=B if j else N[np.arange(1280)[:,None,None],np.arange(5)[None,:,None],q[::2,None,:4]]
            y=x[7::8] if j else x[4::8][np.arange(1280)[:,None],q[::2,:4]]
            e=((out[lo:hi]-y[lo:hi,None])**2).mean(2)
            assert np.allclose(e.mean(0),s[k,2*i+j])
            for o in r['data'][2*i+j]:
                a=(o['t']-28163)//8
                assert lo<=a<hi and np.allclose(o['true'],y[a]) and np.allclose(o['pred'],out[a]) and np.array_equal(o['choice'],A[a])
            assert np.isclose(((out[a,0]-y[a])**2).mean(),e[:,0].max())
    for t in [0,35,511,1023,1024,1279]:
        for l in [0,1,2,4]:
            C,W=np.split(S[t//8,l],2)
            g=q[2*t,4:8] if l==2 else q[2*t,:4]
            M=(np.eye(16) if l==1 else W)[:,g]
            for j in range(4):
                h=A[t,l,:j];D=C-C[:,h]@np.linalg.solve(C[h][:,h],C[h]) if j else C
                idx=np.setdiff1d(q[2*t,8:],h)
                v=((D@M)**2).sum(1)/np.diag(D).clip(1e-12)
                assert np.isclose(v[A[t,l,j]],v[idx].max())
    if k==0:
        f,tx,tq,_=stream(k);assert np.array_equal(x,tx)
        for l,name in enumerate(names):
            alt=x.copy();alt[3::8]=1-x[3::8]
            ix=(np.arange(3,len(x),8)[:,None],A[:,l]);alt[ix]=x[ix]
            for new,original in zip(life(f,alt,q,name),[A,P,B,N,H,S,L]):
                assert np.array_equal(new,original[:,l].reshape(new.shape))
            alt=x.copy();alt[4]=1-x[4]
            assert np.array_equal(step(copy.deepcopy(f),alt[:64],q[:16],name)[3][0],N[0,l])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([770,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6))
for i in [2,4,6]:
    for j in range(1,5):print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
