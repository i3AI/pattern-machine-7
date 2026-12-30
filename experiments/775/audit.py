from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    for j,n in enumerate(sizes):
        def load(key):return np.load(here/f'{key}{n}_{k}.npy')
        loss=load('loss');maps=load('maps');D=load('directions');reply=load('return')
        assert np.allclose(D[:,0,2],D[0,0,2]) and np.allclose(np.linalg.norm(D[:,0],axis=-1),1)
        hist=[];mx=[];last=None
        for b,(X,Y,u,v) in enumerate(stream(k,n)):
            if last is not None:assert np.array_equal(last,X[:,0])
            last=Y[:,-1]
            assert np.allclose((u*v).sum(1),0)
            B,C=maps[b];U,W=D[b];local=X@B
            msg=(X[None]*U[:,:,None]).sum(-1)
            pred=np.concatenate([local+np.roll(msg,1,axis=1)[:,:,:,None]*W[:,:,None],local[None],(local+np.roll(X,1,0)@C)[None]])
            E=pred-Y
            z=np.stack([((E*u[:,None,:]).sum(-1))**2,(E*E).mean(3)])
            mx.append(z[:,0].max((1,2)))
            assert np.allclose(z.mean((2,3)),loss[b])
            hist.append((X[0],Y[0],msg[:,-1].T,Y[0]-local[0]))
            if b in [0,63,67,126,190]:
                wt=np.repeat(.9**np.arange(b,-1,-1),64)
                A,T,Q,R=[np.concatenate(h) for h in zip(*hist)]
                assert np.allclose(maps[b+1,0,0],np.linalg.solve((A.T*wt)@A+.5*np.eye(8),(A.T*wt)@T))
                check_cross=(Q.T*wt)@R
                assert np.allclose(D[b+1,1,:,0],check_cross/((Q**2).T@wt+.5)[:,None])
                h=R[-64:]@check_cross[0]/np.linalg.norm(check_cross[0])
                assert np.allclose(reply[b,-1],h)
            if k==0 and b<191:
                if b==0:cross=np.zeros((3,8));send=cross.copy()
                cross=.9*cross+msg[:,-1]@(Y[0]-local[0])
                h=(cross/np.linalg.norm(cross,axis=1)[:,None])@(Y[0]-local[0]).T
                h[1]=np.roll(h[1],32);h[2]=0
                send=.9*send+h@X[-1]
                assert np.allclose(send[:2]/np.linalg.norm(send[:2],axis=1)[:,None],D[b+1,0,:2,-1])
            for pair in r['data'][j*8:(j+1)*8]:
                for o in pair:
                    if o['b']==b:
                        i,t=o['i'],o['t']
                        assert np.allclose(o['x'],X[i,t]) and np.allclose(o['left'],X[i-1,t]) and np.allclose(o['true'],Y[i,t]) and np.allclose(o['pred'],pred[:,i,t]) and np.isclose(o['reply'][0],reply[b,i,t])
        for i in range(8):
            b,end=[(32,64),(96,128),(160,192),(64,72)][i//2];h=i%2
            assert np.allclose(s[k,j*8+i],loss[b:end,h].mean(0))
            o=r['data'][j*8+i][1];e=np.array(o['pred'][0])-o['true']
            assert np.isclose((e@o['axis'])**2 if not h else (e**2).mean(),np.max(np.array(mx)[b:end,h]))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([775,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5))
for i in (0,2,8,10):
    for j in range(1,5):print(i,j,a[i,j,1:3].round(5),np.flatnonzero(d[:,i,j]<=0))
print(a[[4,12],3,1])
