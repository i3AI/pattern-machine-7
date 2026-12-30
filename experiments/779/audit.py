from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-12)
for k,r in enumerate(rows):
    X,y=inputs(k);p,b,c,z,a,h,g=[np.load(here/f'{key}{k}.npy') for key in keys]
    assert np.allclose(p[4],b.clip(0,1))
    for i in range(10):
        d=[1,4][i%2];sl=slice(2*(i%2),2*(i%2)+2)
        l=4480*(i//2);u=l+4480-d
        e=((p[:,sl,l:u]-y[sl,l+d:u+d])**2).mean((1,3))
        assert np.allclose(e.mean(1),s[k,i])
        for o in r['data'][i]:
            t=o['t'];assert l<=t<u and np.allclose(p[:,sl,t].reshape(6,8),o['pred']) and np.allclose(y[sl,t+d].ravel(),o['true']) and np.allclose(o['x'],X[t]) and np.allclose(o['a'],a[:,t])
        assert np.isclose(e[0,t-l],e[0].max())
    rng=np.random.default_rng([779,k,1])
    send=np.repeat(unit(rng.normal(size=(1,2,4))),6,0)
    relay=np.repeat(unit(rng.normal(size=(1,2))),6,0)
    cross=send*0;signal=relay*0
    for t in range(0,len(X),64):
        assert np.allclose(z[:,:,t:t+64],np.einsum('tni,mni->mnt',c[t:t+64],send))
        assert np.allclose(a[:,t:t+64],np.einsum('mnt,mn->mt',z[:,:,t:t+64],relay))
        I=slice(max(0,t-4),t+60)
        cross=.9*cross+np.einsum('mnt,tni->mni',g[:,:,I],c[I])
        signal=.9*signal+np.einsum('mnt,mt->mn',z[:,:,I],h[:,I])
        send=np.where(np.linalg.norm(cross,axis=2,keepdims=True)<1e-12,send,unit(cross))
        relay=np.where(np.linalg.norm(signal,axis=1,keepdims=True)<1e-12,relay,unit(signal))
    for block in (1,70,141,220,349):
        t=64*block;I=np.arange(t-4)
        w=.9**(block-1-(I+4)//64)
        wt=.9**(block-1-np.arange(t)//64)
        assert np.allclose(c[t],X[t]-np.average(X[:t],axis=0,weights=wt))
        V=(z[:,:,:t-4]*(h[:,:t-4]*w)[:,None]).sum(-1)
        valid=np.linalg.norm(V,axis=1)>=1e-12
        assert np.allclose(a[valid,t],(unit(V)*z[:,:,t]).sum(1)[valid]),(k,t,V,a[:,t])
        U=np.einsum('mnt,tni,t->mni',g[:,:,:t-4],c[:t-4],w)
        valid=np.linalg.norm(U,axis=2)>=1e-12
        assert np.allclose(z[:,:,t][valid],(unit(U)*c[t]).sum(2)[valid]),(k,t)
        ret=[]
        for j,d in enumerate([1,1,4,4]):
            A=np.column_stack([y[j],np.ones(len(X))]);T=A[I]
            Y=y[j,I+d]
            assert np.allclose(b[j,t],A[t]@np.linalg.solve((T.T*w)@T+.5*np.eye(5),(T.T*w)@Y))
            E=Y-b[j,I];R=c.reshape(len(X),8)
            H=np.stack([a[0],a[2+j],a[1],R.mean(1)])
            W=((H[:,I]*w)@E)/(.5+H[:,I]**2@w)[:,None]
            assert np.allclose((b[j,t]+H[:,t,None]*W).clip(0,1),p[:4,j,t])
            ret.append(W@E[-1])
            assert np.allclose((b[j,t]+R[t]@np.linalg.solve((R[I].T*w)@R[I]+.5*np.eye(8),(R[I].T*w)@E)).clip(0,1),p[5,j,t])
        assert np.allclose(h[0,t-5],np.sum(ret,0)[0]) and np.allclose(h[2:,t-5],np.array(ret)[:,1])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([779,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6))
for i in (6,7,8,9):
    for j in range(1,6):print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
    print('separate vs mean,private',np.quantile((v[:,i,[3,4]]-v[:,i,1:2])[idx].mean(1),.025,0))
