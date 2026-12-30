from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');G=[]
def check(k,size):
    train,E,order,pos,rand=scene(k,size)
    _,_,_,sh=actions(k,size);n=len(order)
    st=np.load(here/f'state{k}_{size}.npy')
    for layer in st:
        m=layer[:,:64];votes=np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i==j:continue
                common=(m[i]>=0)&(m[j]>=0)&(m[j,m[i]]>=0)&(m[i,m[j]]>=0)
                if common.sum()>=8 and (m[j,m[i,common]]==m[i,m[j,common]]).mean()>=.9:votes[i]+=1
        assert np.array_equal(votes>(n-1)/2,layer[:,64])
        assert np.array_equal(order<size,layer[:,68])
    G.append((st[:,:,64]==(order<size)).all(1))
    for l,pred in enumerate(np.load(here/f'raw{k}_{size}.npy')):
        x,p,q,y,src=E[l%2]
        assert (((order[p]>=size)&(order[p]<n-1)).sum(2)==1).all()
        assert ((order[p]==n-1).sum(2)==(np.arange(128)%2==0)[:,None]).all()
        u,v=np.broadcast_to(pos.T[:,None,None,:],(2,128,4,64)).copy()
        for key in p.transpose(2,0,1)[::-1]:
            op=order[key][:,:,None];dr,dc=sh[key].transpose(2,0,1)
            u,v=np.where(op==n-1,u,np.where(op>=size,v,u)+dr[:,:,None]),np.where(op==n-1,np.where(u%2,7-v,v),np.where(op>=size,7-u,v)+dc[:,:,None])
        sheet=sheets(k)[l%2].reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28)
        assert np.array_equal(y,sheet[np.arange(128)[:,None,None]+128*(1-l%2),u+10,v+10])
        layer=st[l//2];l+=8*(size==8)//2
        payoff=np.take_along_axis(y,q[:,None,None],2)[:,:,0]
        pick=np.take_along_axis(pred,q[:,None,None,None],3)[:,:,:,0].argmax(2)
        for j,e in enumerate([payoff.max(1)[:,None]-np.take_along_axis(payoff,pick,1),np.square(pred-y[:,None]).mean((2,3))]):
            assert np.allclose(s[k,l*2+j],e.mean(0))
            for b,i in zip(rows[k]['data'][l*2+j],[0,e[:,0].argmax()]):
                h=b['q']
                assert i==b['t'] and np.array_equal(b['true'],y[i,:,h]) and np.array_equal(b['pred'],pred[i,:,:,h])
                assert np.array_equal(b['group'],np.flatnonzero(layer[:,64]))
for k in range(12):
    for size in (4,8):check(k,size)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([797,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,s)
print('correct groups',np.array(G).reshape(12,2,2).sum(0));print(v.mean(0).round(5))
for i in range(0,16,2):print(i,'lower',a[i+1,1:5,1].round(5),'regret',a[i,4,1:3].round(5),'misses',[np.flatnonzero(d[:,i+1,j]<=0).tolist() for j in range(1,5)])
