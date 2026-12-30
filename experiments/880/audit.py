from run import *
rows=json.loads((here/'results.json').read_text())
def solve(a,b,q):
    v=a-a.mean(0);n=a.shape[1]
    w=np.linalg.lstsq(np.vstack([v,np.eye(n)*np.sqrt(.01*len(a))]),np.r_[b-b.mean(),np.zeros(n)],rcond=None)[0]
    return (q-a.mean(0))@w+b.mean()
for k,r in enumerate(rows):
    x,o,m,_=sample(k);d=dict(np.load(here/f'raw{k}.npz'))
    if k==0:
        for j in range(4):
            z=np.where(m,x,33.)
            h=slice(3*j,3*j+3)
            t=1152
            z[t,h]=50;z[t+1:]=22
            alt=online(z[:1216],m[:1216])
            assert np.allclose(alt['post'][:t],d['post'][:t]) and np.allclose(alt['post'][t,:,h],d['post'][t,:,h])
    for t in [1152,24704,50176]:
        ix=np.arange(t-1024,t+1)
        for j in range(4):
            p=d['prior'][:,j];q=d['post'][:,j]
            a=np.where(m[ix-1],x[ix-1],(p if j==1 else q)[ix-1])-.5
            obs=np.where(m[ix],x[ix]-(p[ix] if j<2 else .5),0)
            for c in [0,4,8,11]:
                hit=m[ix[:-1],c]
                same=np.arange(12)//3==c//3
                target=x[ix[:-1],c][hit]
                v=a[:,same];u=obs[:,~same]
                if j==3:
                    b=np.c_[a,u]
                    y=solve(b[:-1][hit],target,b[-1])
                    prev=solve(b[:-1][hit],target,np.r_[a[-1],np.zeros(9)])
                else:
                    prev=solve(v[:-1][hit],target,v[-1])
                    y=p[t,c]+solve(u[:-1][hit],target-p[ix[:-1],c][hit],u[-1])
                assert np.allclose(np.clip(prev,0,1),p[t,c]) and np.allclose(np.clip(y,0,1),q[t,c])
    for j in range(27):
        start=[1,2,0][j//9]*24576+o.argsort()[j%9//3]*8192
        ix=start+np.arange(8192)
        if j%3!=1:ix=ix[m[ix].any(1)]
        mask=~m[ix] if j%3!=1 else np.ones_like(m[ix])
        z=d['post' if j%3==0 else 'prior'][ix][:,[0,1,1,2,3]]
        z[:,2]=d['prior'][ix,1]
        e=np.average((z-x[ix,None])**2,axis=2,weights=np.broadcast_to(mask[:,None],z.shape))
        assert np.allclose(e.mean(0),r['cost'][j])
        for a,h in zip(r['data'][j],[0,e[:,0].argmax()]):
            assert np.allclose(a['pred'],z[h]) and np.allclose(a['truth'],x[ix[h]])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([880,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(18):
 if i%3!=2:print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),a[i,2,2].round(6))
 if i%3==0:print('vs Local',np.quantile((v[:,i,2,None]-v[:,i,[1,3,4]])[idx].mean(1),.025,0).round(6),[np.where(d[:,i,j]<=0)[0].tolist() for j in [2,4]])
