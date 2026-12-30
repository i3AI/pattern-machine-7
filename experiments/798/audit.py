from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');groups=[];acc=[]
for k,r in enumerate(rows):
    train,E,order,pos,rand=scene(k,8)
    st=np.load(here/f'state{k}.npy')
    groups.append((st[:,:,:,64]==(order<8)).all(2))
    rng=np.random.default_rng([798,k])
    sums=np.zeros(64);counts=np.zeros(64)
    biases=[];options=[]
    for practice,check in train:
        a,X,Y=partial(practice,rng,24);_,U,V=partial(check,rng,24)
        for z in [X,Y,U,V]:assert (np.isfinite(z).sum(1)==24).all()
        sums+=np.nansum(Y,0);counts+=np.isfinite(Y).sum(0);biases.append(sums/counts)
        options.extend([rng.random((128,64)).argsort(1) for _ in range(2)])
    for size in (4,8):
        old=np.load(here.parent/f'797/state{k}_{size}.npy')
        for layer in old:
            dummy=Model(len(layer));dummy.m=layer[:,:64];dummy.frame=None;dummy.group=np.zeros(len(layer),bool)
            for _,p,*_ in (E if size==8 else scene(k,size)[1]):assert np.array_equal(dummy.maps(p),chain(p,dummy.m))
    for l,b in enumerate(np.load(here/f'raw{k}.npy')):
        x,p,q,y,src=E[l%2];ix=np.arange(128)
        M=b[:,:,:4].astype(int);A=b[:,:,4:8].astype(int);V=b[:,:,8:12];pred=b[:,:,12:]
        assert (np.diff(np.sort(A,2),axis=2)>0).all() and A.min()>=0 and A.max()<64
        assert np.array_equal(A[:,1],options[l][:,:4])
        assert np.array_equal(V,x[ix[:,None,None],A])
        assert np.array_equal(M[:,5],src[ix,:,q])
        assert (M[:,:3]==M[:,:1]).all()
        for j in [0,2,3,4,5]:
            wanted=M[:,j];used=(wanted+5*(j==2))%64
            assert ((wanted<0)|(used[:,:,None]==A[:,j,None,:]).any(2)).all()
            if j in [0,3,5]:
                assert np.allclose(pred[:,j],np.where(wanted<0,biases[l//2][q,None],x[ix[:,None],wanted]))
        acc.append((M==M[:,5:]).mean((0,2)))
        T=y[ix,:,q]
        for j,e in enumerate([T.max(1)[:,None]-np.take_along_axis(T,pred.argmax(2),1),((pred-T[:,None])**2).mean(2)]):
            assert np.allclose(s[k,2*l+j],e.mean(0))
            for obs,i in zip(r['data'][2*l+j],[0,e[:,0].argmax()]):
                assert i==obs['t'] and np.array_equal(obs['true'],T[i]) and np.array_equal(obs['pred'],pred[i])
                assert np.array_equal(obs['a'],A[i]) and np.array_equal(obs['x'],V[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([798,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print('groups',np.sum(groups,0),'address',np.array(acc).reshape(12,4,6).mean(0).round(3))
print(v.mean(0).round(5));print(a[::2,1:,1:3].round(5))
for i in range(0,8,2):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in [1,2,3]])
print('ink change',np.quantile((s[:,4,0]-s[:,0,0])[idx].mean(1),[.025,.975]))
