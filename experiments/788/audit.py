from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    x,_=source(k)
    for tag in ['a','p']:
        old=np.load(here.parent/f'783/{tag}{k}.npy')[:,3]
        assert old.tobytes()==np.load(here/f'{tag}{k}.npy').tobytes()
    act=np.load(here/f'a{k}.npy')
    for l in range(10):
        b=np.load(here/f'b{k}_{l}.npy');h=[1,4][l%2];t=b[:,0].astype(int)
        assert np.array_equal(t,np.hstack([np.arange(i+h-1,i+64-h,h) for i in range(4480*(l//2)+2240,4480*(l//2+1),64)]))
        A=act[t];y=2*x[(t+h)[:,None],A]-1;Y=y[:,P].prod(2)
        p=b[:,8:].reshape(len(t),7,6)
        assert (abs(p)<=1).all() and np.array_equal(p[:,5],b[:,1:5][:,P].prod(2))
        for j in range(3):
            use=b[:,5+j,None]==np.arange(6)
            assert np.array_equal(p[:,j],np.where(use,p[:,3],p[:,4]))
        e=((p-Y[:,None])**2).mean(2)
        assert np.allclose(e.mean(0),s[k,l])
        for ex,i in zip(r['data'][l],[0,e[:,0].argmax()]):
            assert ex['t']==t[i] and np.array_equal(p[i],ex['pred']) and np.array_equal(Y[i],ex['true'])
            assert np.array_equal(ex['x'],2*x[t[i],A[i]]-1)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([788,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6));print(a[4:,1:,1].round(6))
for i in range(4,10):print(i,np.flatnonzero(d[:,i,1]<=0),np.quantile((v[:,i,4]-v[:,i,3])[idx].mean(1),[.025,.975]))
