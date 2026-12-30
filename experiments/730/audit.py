from run import *
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
success=[]
for k,row in enumerate(rows):
    _,u,m,w,h,v,ids,x,g=world(k);r=np.random.default_rng([730,k])
    choices=np.load(here/f'choices{k}.npy')
    used=np.array(row['used']);ass=np.array(row['assigned'])
    assert np.array_equal(used[8:],ass[:-8]) and (used[:8]==-1).all()
    maj=[int(np.bincount(ass[v==j,0]).argmax()) for j in range(6)]
    success.append(len(set(maj[:3]))==3 and maj[3:]==[maj[1],maj[0],maj[2]] and all((ass[v==i,0]==maj[i]).mean()>.5 for i in range(6)))
    print(k,maj,success[-1])
    sample={e['t']:e for a in row['data'] for e in a}
    agent=Agent(w,h,0)
    for t in range(0,len(v),8):
        sl=slice(t,t+8)
        a,goal,noise,perm,rand=offers(r)
        p=choices[sl]
        assert np.array_equal(p[:,:,1],rand) and (p[:,:,5]==0).all()
        z=np.stack([feat(b,u[i])@m for b,i in zip(a,ids[sl])])
        val=np.einsum('nbac,nbc->nba',z,goal)
        loss=val.max(2,keepdims=True)-val[np.arange(8)[:,None,None],np.arange(256)[None,:,None],p]
        assert np.allclose(loss.mean(1),scores[k,0,sl])
        if k==0:
            if not agent.slots:assert (p[:,:,0]==0).all()
            else:
                q=agent.slots[agent.active].issue(a.reshape(-1,4,12))[0][:,0].reshape(8,256,4,6)
                assert np.array_equal((q*goal[:,:,None]).sum(-1).argmax(2),p[:,:,0])
            ix=np.arange(8)[:,None],np.arange(256),p[:,:,0]
            raw=a[ix].reshape(8,16,16,12)
            y=(z[ix]+noise).reshape(8,16,16,6)
            shuffled=np.take_along_axis(y,perm[...,None],axis=2)
            assert agent.train(raw,shuffled)==ass[t,0]
        for j in range(8):
            if t+j not in sample:continue
            e=sample[t+j]['actual']
            assert np.allclose(e['x'],a[j,0]) and np.allclose(e['y'],z[j,0])
            assert np.array_equal(e['pick'],p[j,0])
            assert np.array_equal((np.array(e['p'])@goal[j,0]).argmax(1)[[0,2,3,4]],p[j,0,[0,2,3,4]])
    for j,mask in enumerate(masks(v)):
        assert np.allclose(scores[k,:,:len(v)][:,mask].mean(1),row['cost'][3*j:3*j+3])
        for e in row['data'][j]:
            t=e['t'];p=np.array(e['p']);y=feat(x[t],u[ids[t]])@m
            pick=(p@g[t]).argmax(1)
            assert np.array_equal(pick,e['pick']) and np.allclose(scores[k,1,t],(y@g[t]).max()-(y@g[t])[pick])
            assert np.allclose(scores[k,2,t],((p-y)**2).mean((1,2)))
print('reused',sum(success))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([730,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::3].round(5),v.mean(0)[22:].round(5))
for i in (21,22,23):
    print(a[i,:,1:3].round(5),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
