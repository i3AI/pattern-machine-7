from run import *
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
prior=here/'earlier-timing'/'scores.npy'
if prior.exists():assert np.array_equal(np.load(prior)[:,:,:,[0,1,2,5]],scores[:,:,:,[0,1,2,5]])
success=[]
for k,row in enumerate(rows):
    r,u,m,w,h,v,ids,x,g=world(k)
    assert np.array_equal(row['visits'],v)
    used=np.array(row['used']);ass=np.array(row['assigned'])
    assert (used[:8]==-1).all() and np.array_equal(used[8:],ass[:-8])
    assert np.array_equal(ass,ass[::8].repeat(8,0))
    assert np.all(ass[:,2]==0)
    maj=[np.bincount(ass[v==j,0]).argmax() for j in range(6)]
    success.append(len(set(maj[:3]))==3 and maj[3:]==[maj[1],maj[0],maj[2]])
    print(k,maj,[(ass[v==i,0]==maj[i]).mean().round(2) for i in range(6)])
    for j,mask in enumerate(masks(v)):
        assert np.allclose(scores[k,:,:len(v)][:,mask].mean(1),row['cost'][2*j:2*j+2])
        for e in row['data'][j]:
            t=e['t'];p=np.array(e['p'])
            y=feat(x[t],u[ids[t]])@m
            assert np.allclose(e['y'],y) and np.allclose(e['x'],x[t]) and mask[t]
            pick=(p@g[t]).argmax(1)
            assert np.array_equal(pick,e['pick']) and np.allclose(scores[k,0,t],(y@g[t]).max()-(y@g[t])[pick])
            assert np.allclose(scores[k,1,t],((p-y)**2).mean((1,2)))
    if k>0:continue
    mem=[Memory(w,h,t) for t in ['error','means','one']]
    named=[];fresh=None
    for t in range(0,len(v),8):
        z=x[t:t+8]
        p=np.zeros((8,6,8,6));a,b,c=[q.issue(z) for q in mem]
        p[:,0],p[:,1],p[:,2],p[:,5]=a[:,:,0],b[:,:,0],c[:,:,0],a[:,:,1]
        selected=[]
        for j in range(8):
            i=ids[t+j]
            if i==len(named):named.append(Unit(w[i],h[i],named))
            if t+j==0 or v[t+j]!=v[t+j-1]:fresh=Unit(w[i],h[i],[])
            selected.append((fresh,named[i]))
            for f,q in enumerate(selected[-1]):p[j,3+f]=q.issue(z[j:j+1])[0][0,0]
        truth=np.stack([feat(z[j],u[ids[t+j]])@m for j in range(8)])
        assert np.allclose(scores[k,1,t:t+8],((p-truth[:,None])**2).mean((2,3)))
        raw,y=draw(r,u,m,ids[t:t+8])
        for j,pair in enumerate(selected):
            for q in pair:q.learn(raw[j],y[j])
        for j,q in enumerate(mem):
            if j==0 and q.slots:
                e=[np.mean((s.issue(raw.reshape(-1,16,12))[0][:,0].mean(1)-y.mean(2).reshape(-1,6))**2) for s in q.slots]
                choose=np.argmin(e)
                if len(e)<3 and q.age[len(e)-1]>=96 and min(e)>.9*np.mean(y.mean(2)**2):choose=len(e)
                assert choose==ass[t,j]
            assert q.train(raw,y)==ass[t,j]
print('reused',sum(success))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([728,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::2].round(5),a[14,:,1:3].round(5))
print([np.flatnonzero(d[:,14,j]<=0).tolist() for j in range(1,6)])
