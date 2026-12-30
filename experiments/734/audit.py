from run import *
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    assert np.array_equal(np.load(here/f'practice{k}.npy'),np.load(here.parent/'730'/f'choices{k}.npy')[:len(world(k)[5]),:,0])
    idx,rot,b,state,st,(x,g),(xx,gg)=setup(k);_,u,m,*_=world(k)
    state=np.tile(state,(7,1));act=np.load(here/f'acts{k}.npy')
    samples={e['t']:e for pair in row['data'] for e in pair}
    if k==0:
        net,*_=practice(k)
        ps,_=codes(net,np.concatenate([x,xx],1));n=len(ps)
        err=np.zeros(n);G=np.tile(.1*np.eye(13),(n,1,1));B=np.zeros((n,13,6))
    for t,c in enumerate((idx+k)%2):
        z=feat(x[t],u[c])@m@rot[c]
        y=move(state[:,None],z[None],b)
        yy=move(st[t],feat(xx[t],u[c])@m@rot[c],b)
        pick,test,sel=act[t]
        v=y@g[t];q=yy@gg[t]
        assert np.allclose(v.max(1)-v[np.arange(7),pick],scores[k,t,0])
        assert np.allclose(q.max()-q[test],scores[k,t,1])
        if t in samples:
            e=samples[t];p=np.array(e['p'])
            assert np.array_equal((p@g[t]).argmax(1),pick)
            assert np.allclose(e['state'],state) and np.allclose(e['y'],y)
            assert np.allclose(e['probe']['y'],yy)
            assert np.allclose(((np.array(e['probe']['p'])-yy)**2).mean((1,2)),scores[k,t,2])
        if k==0:
            f=np.stack([np.column_stack([z[t],np.repeat([state[0],st[t]],8,0),np.ones(16)]) for z in ps])
            p=f@np.linalg.solve(G,B);j=err.argmin()
            assert sel[0]==j and (p[j,:8]@g[t]).argmax()==pick[0] and (p[j,8:]@gg[t]).argmax()==test[0]
            a=pick[0];target=y[0,a]
            err=.85*err+((p[:,a]-target)**2).sum(1)
            G+=np.einsum('ni,nj->nij',f[:,a],f[:,a]);B+=f[:,a,:,None]*target
        state=y[np.arange(7),pick]
    for i,mask in enumerate(masks(idx)):assert np.allclose(row['cost'][3*i:3*i+3],scores[k,:len(idx)][mask].mean(0))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([734,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(5))
print(a[9,:,1:3].round(5),[np.flatnonzero(d[:,9,j]<=0).tolist() for j in range(1,7)])
