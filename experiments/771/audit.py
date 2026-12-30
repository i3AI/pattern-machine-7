from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    for j,key in enumerate(['actions','pred','before','next','history','votes','prior']):
        assert np.array_equal(load(f'prefix{j}_'),np.load(here.parent/'769'/f'{key}{k}.npy')[:,0])
    A,P,H,S,L,x,q=[load(key) for key in ['actions','pred','history','state','prior','x','q']]
    assert np.array_equal(x,np.load(here.parent/'770'/f'x{k}.npy'))
    assert np.array_equal(q,np.random.default_rng([771,k]).random((1280,3,16)).argsort(2))
    assert np.array_equal(A[:,4],np.random.default_rng([771,k,1]).random((1280,16)).argsort(1)[:,:4])
    assert np.array_equal(A[:,3],np.tile(np.arange(16).reshape(4,4),(320,1)))
    assert (np.diff(np.sort(A,2),axis=2)>0).all()
    assert np.array_equal(np.take_along_axis(H,A,2),np.take_along_axis(x[3::8,None],A,2))
    Y=x[np.arange(3,len(x),8)[:,None]+[1,2,4]]
    gap=[];reg=[]
    for j in range(3):
        def diff(z):
            i=np.arange(1280)[:,None]
            return z[i,q[:,j,::2]]-z[i,q[:,j,1::2]]
        target=diff(Y[:,j])[:,None]
        u=np.stack([diff(p) for p in P[:,:,j].transpose(1,0,2)],1)
        gap.append(((u-target)**2).mean(2));reg.append(np.where((u<0)==(target<0),0,abs(target)).mean(2))
    for i,e in enumerate([np.mean(gap,0),np.mean(reg,0)]+[((P[:,:,j]-Y[:,None,j])**2).mean(2) for j in range(3)]):
        for z,(lo,hi) in enumerate([(0,1024),(1024,1280)]):
            assert np.allclose(e[lo:hi].mean(0),s[k,i+5*z])
            for o in r['data'][i+5*z]:
                u=(o['t']-28163)//8
                assert lo<=u<hi and np.allclose(P[u],o['pred']) and np.allclose(Y[u],o['true']) and np.array_equal(q[u],o['q']) and np.array_equal(A[u],o['choice'])
            assert np.isclose(e[u,0],e[lo:hi,0].max())
    for b in (0,35,127,128,159):
        for l in range(3):
            C=S[b,l,:,:16];M=S[b,l,:,16:32 if l else 64]
            for j in range(4):
                h=A[b*8,l,:j]
                D=C-C[:,h]@np.linalg.solve(C[h][:,h],C[h]) if j else C
                val=np.diag(D).copy() if l==2 else np.sum((D@M)**2,1)/np.diag(D).clip(1e-12)
                val[h]=-np.inf
                assert np.isclose(val[A[b*8,l,j]],val.max())
    if k==0:
        f,_,_,_=stream(k)
        order=np.random.default_rng([771,k,1]).random((1280,16)).argsort(1)
        for l,name in enumerate(names):
            alt=x.copy();alt[3::8]=1-x[3::8]
            ix=(np.arange(3,len(x),8)[:,None],A[:,l]);alt[ix]=x[ix]
            for new,original in zip(life(f,alt,order,name),[A,P,H,S,L]):assert np.array_equal(new,original[:,l])
            alt=x.copy();alt[4:8]=1-x[4:8]
            assert np.array_equal(step(copy.deepcopy(f),alt[:64],order[:8],name)[1][0],P[0,l])
            U=np.eye(16)
            for j,site in enumerate(f.actor.sites):
                assert np.allclose(U@site.B[16:32],S[0,l,:,16+16*j:32+16*j])
                U=U@(site.U@site.U.T)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([771,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6),a[[2,3,4,7,8,9],4,1])
for i in (0,5):
    for j in range(1,5):print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
