from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');null=[]
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
for k,r in enumerate(rows):
    zero=[]
    for j,n in enumerate(sizes):
        def load(key):return np.load(here/f'{key}{n}_{k}.npy')
        p,L,R,H,J,B,z,a,reply,down,loss=map(load,keys+['loss'])
        assert np.allclose(L[:,[1,3]],L[0,0]) and np.allclose(R[:,[2,3]],R[0,0])
        assert np.all(down[:,[1,3]]==0)
        X=[];Y=[];mx=[];base=[]
        for b,(x,y,u) in enumerate(stream(k,n)):
            flat=x.transpose(1,0,2).reshape(64,-1);X.append(flat);Y.append(y)
            assert np.allclose((x[None]*L[b,:,:,None]).sum(-1),z[b])
            assert np.allclose((z[b,:4]*R[b,:,:,None]).sum(1),a[b])
            assert np.allclose(p[b,:4],a[b,:,:,None]*H[b,:,None]) and np.allclose(p[b,4],z[b,4].T@J[b]) and np.allclose(p[b,5],flat@B[b])
            e=p[b]-y;cost=np.stack([((e*u).sum(-1))**2,(e**2).mean(2)])
            assert np.allclose(cost.mean(2),loss[b]);mx.append(cost[:,0].max(1))
            base.append(((y@u)**2).mean())
            if b<255:
                assert np.allclose(reply[b],unit(H[b+1])@y.T)
                assert np.allclose(down[b,4],unit(J[b+1])@y.T)
                assert np.allclose(abs(down[b,[0,2]]),abs(reply[b,[0,2],None]))
            if k==0 and b in [1,65,101,189,240]:
                w=np.repeat(.9**np.arange(b-1,-1,-1),64)
                A=np.vstack(X[:-1]);T=np.vstack(Y[:-1])
                assert np.allclose(B[b],np.linalg.solve((A.T*w)@A+.5*np.eye(n*n),(A.T*w)@T))
                for h in range(4):
                    h0=a[:b,h].ravel()
                    assert np.allclose(H[b,h],(w*h0)@T/(.5+w@(h0**2)))
                    g=(w*reply[:b,h].ravel())@np.vstack(z[:b,h].transpose(0,2,1))
                    if h<2:assert np.allclose(unit(g),R[b,h])
                    if h in (0,2):assert np.allclose(down[b-1,h],np.sign(g)[:,None]*reply[b-1,h])
                for h in (0,2,4):
                    g=(w*down[:b,h,0].ravel())@A[:,:n]
                    assert np.allclose(unit(g),L[b,h,0])
        zero.append(np.mean(base[224:]))
        for i,(lo,hi) in enumerate(phases):
            for h in (0,1):
                q=j*8+2*i+h
                assert np.allclose(loss[lo:hi,h].mean(0),s[k,q])
                for o in r['data'][q]:
                    b,t=o['b'],o['t']
                    assert lo<=b<hi and np.allclose(X[b][t].reshape(n,n),o['x']) and np.allclose(p[b,:,t],o['pred']) and np.allclose(Y[b][t],o['true']) and np.allclose(z[b,:,:,t],o['z'])
                e=np.array(o['pred'][0])-o['true']
                assert np.isclose((e@o['axis'])**2 if not h else (e**2).mean(),np.max(np.array(mx)[lo:hi,h]))
    null.append(zero)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([776,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5))
for i in (0,2,8,10):
    for j in range(1,6):print(i,j,a[i,j,1:3].round(5),np.flatnonzero(d[:,i,j]<=0))
print('null',np.quantile((v[:,[4,12],0]-null)[idx].mean(1),.975,0))
