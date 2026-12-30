from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');G=[];B=[]
for k,r in enumerate(rows):
    train,E,order,pos,rand=scene(k)
    st=np.load(here/f'state{k}.npy')
    best=st[:,:,0].argmin(1);G.append((order[groups[best]]<4).all(1))
    B.append((st[np.arange(2),best,2:8]>.01)[:,order.argsort()])
    for l,pred in enumerate(np.load(here/f'raw{k}.npy')):
        x,p,q,y,src=E[l%4]
        assert ((order[p]==5).sum(2)==l%2).all()
        u,v=np.broadcast_to(pos.T[:,None,None,:],(2,128,4,64)).copy()
        for key in order[p].transpose(2,0,1)[::-1]:
            f=key[:,:,None]
            u,v=np.where(f==4,v,u+(f==0)-(f==1)),np.where((f==4),7-u,np.where((f==5)&(u%2==1),7-v,v+(f==2)-(f==3)))
        sheet=sheets(k)[l%4//2].reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28)
        assert np.array_equal(y,sheet[np.arange(128)[:,None,None]+128*(l%4<2),u+10,v+10])
        assert np.array_equal(src>=0,(u>=0)&(u<8)&(v>=0)&(v<8))
        payoff=np.take_along_axis(y,q[:,None,None],2)[:,:,0]
        pick=np.take_along_axis(pred,q[:,None,None,None],3)[:,:,:,0].argmax(2)
        for j,e in enumerate([payoff.max(1)[:,None]-np.take_along_axis(payoff,pick,1),np.square(pred-y[:,None]).mean((2,3))]):
            assert np.allclose(s[k,l*2+j],e.mean(0))
            for b,i in zip(r['data'][l*2+j],[0,e[:,0].argmax()]):
                h=b['q']
                assert i==b['t'] and np.array_equal(b['true'],y[i,:,h]) and np.array_equal(b['pred'],pred[i,:,:,h])
                assert np.array_equal(b['group'],groups[best[l//4]]) and np.array_equal(x[i],b['x'])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([796,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,s)
print('groups',np.sum(G,0),'gates',np.sum(B,0))
print(v.mean(0).round(5))
for i in range(0,16,4):
    y=d[:,[i+1,i+3],3:5].mean(1)
    print(i,'regret v direct',a[[i,i+2],2,1:3],'ordinary v direct',a[i+1,2,1:3],'warp v forced',a[i+3,1,1:3],'pooled',np.quantile(y[idx].mean(1),[.025,.975],0),'misses',np.flatnonzero(d[:,i+1,2]<=0),np.flatnonzero(d[:,i+3,1]<=0))
print('ink change',np.quantile((v[:,8,0]-v[:,0,0])[idx].mean(1),[.025,.975]))
