from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=dict(np.load(here/f'raw{k}.npz'))
    y,m,probe=stream(k);P=D['P'];H=D['H']
    with np.load(here.parent/f'838/raw{k}.npz') as z:
        base=Learner();base.fast=z['W'][4];base.raw[-2:]=z['tail']
    assert np.allclose(np.linalg.norm(D['G'][:,:4],axis=2),1)
    means=np.where(m,y-.5,0.).reshape(-1,16,12).sum(1)/m.reshape(-1,16,12).sum(1)
    assert np.allclose(H[1:,1],means[:-1]) and np.allclose(H[1:,0],H[:-1,1])
    if k==0:
        z=y.copy();z[~m]=99
        alt=learn(base.fast,base.raw[-2:],z,m,probe,k)
        for name in D:assert np.array_equal(alt[name],D[name])
        R=advance(base,y,m)
        assert np.allclose(P[:,4],R['F'])
    for j in range(3):
        seq=probe[:,j]
        h=np.stack([seq[:,i-32:i].reshape(3,2,16,12).mean(2)-.5 for i in range(32,352,16)],1)
        u=np.concatenate([h.reshape(3,20,24),np.ones((3,20,1))],2)
        pred=np.clip(u@D['upper'].transpose(0,2,1),-.5,.5)
        for i,p in enumerate([pred,h[:,:,1]]):
            context=np.concatenate([p,np.full((3,20,1),.2)],2)
            assert np.allclose(context/np.linalg.norm(context,axis=2,keepdims=True),D['ctx'][:,j,:,i])
        q=np.concatenate([seq[:,30:-2]-.5,seq[:,31:-1]-.5,np.ones((3,320,1))],2)
        ctx=D['ctx'][:,j].repeat(16,1)
        for i in range(6):
            f=np.concatenate([q,(ctx[:,:,i,:,None]*q[:,:,None,:]).reshape(3,320,325)],2)
            assert np.allclose(np.clip(.5+f@D['saved'][:,i].transpose(0,2,1),0,1),D['test'][:,j,:,i])
    cases=[(D['test'][:,j].reshape(-1,6,12),probe[:,j,32:].reshape(-1,12)) for j in range(3)]
    for j in range(3):
        t=np.arange(len(y))
        for h in [t%1024>=512,t%1024<128]:
            select=(t//1024%3==j)&h
            cases.append((P[select],y[select]))
    for j in range(3):
        select=np.arange(len(H))//64%3==j
        p=np.zeros((select.sum(),6,12));p[:,0]=D['A'][select];p[:,1]=H[select,1]
        cases.append((p,y.reshape(-1,16,12)[select].mean(1)-.5))
    for j,(p,t) in enumerate(cases):
        e=((p-t[:,None])**2).mean(2)
        assert np.allclose(r['cost'][j],e.mean(0))
        for ex,i in zip(r['data'][j],[0,e[:,0].argmax()]):
            assert np.array_equal(ex['pred'],p[i]) and np.array_equal(ex['truth'],t[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([839,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for j in [0,1]:
    for h in [0,1,3,5,7]:
        print(j,h,np.percentile((v[:,h]-v[:,h,j:j+1])[idx].mean(1),[2.5,97.5],axis=0).round(5))
print(a[9:,1,1:3])
for h in [0,1]:print(h,[np.flatnonzero(d[:,h,i]<=0).tolist() for i in range(1,6)])
