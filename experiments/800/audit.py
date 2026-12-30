from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');exact=[];cal=[]
for k,r in enumerate(rows):
    _,order,pos,shifts=actions(k,8);A,f,t,draw,w=tasks(k,pos,order,shifts)
    P,pred,Y,loss=[np.load(here/f'{key}{k}.npy') for key in ['plans','pred','y','loss']]
    paths=np.concatenate([P,w[:,None]],1)
    assert (paths[:,:,:,None]==A[:,None]).any(3).all()
    assert (np.diff(np.sort(A,2),axis=2)>0).all() and (t[:,0]!=t[:,1]).all()
    samples=np.take_along_axis(A.transpose(0,2,1),draw,1)
    assert (P[:,2,None]==samples).all(2).any(1).all()
    u,v=np.broadcast_to(pos[f].transpose(2,0,1)[:,:,None,:],(2,256,8,2)).copy()
    for key in paths.transpose(2,0,1)[::-1]:
        op=order[key][:,:,None];dr,dc=shifts[key].transpose(2,0,1)
        u,v=np.where(op==12,u,np.where(op>=8,v,u)+dr[:,:,None]),np.where(op==12,np.where(u%2,7-v,v),np.where(op>=8,7-u,v)+dc[:,:,None])
    z=np.stack([u,v],-1)
    assert np.array_equal(z[:,-1],pos[t]) and np.array_equal(z[:,:-1],Y)
    e=np.minimum(1,np.sqrt(((Y-pos[t][:,None])**2).sum(-1))/7).mean(2)
    assert np.allclose(e,loss) and np.allclose(e.mean(0),s[k,0]) and np.allclose(e[:,5:],pred[:,5:])
    assert np.isfinite(pred).all()
    exact.append((e==0).mean(0));cal.append(np.abs(pred-e).mean(0))
    for obs,i in zip(r['data'][0],[0,e[:,0].argmax()]):
        for name,Z in [('options',A),('plans',P),('pred',pred),('y',Y),('loss',loss),('goal',pos[t])]:
            assert np.array_equal(obs[name],Z[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([800,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,s)
print(v.mean(0));print(np.mean(exact,0),np.mean(cal,0));print(a[0])
print('ideal headroom',np.quantile((v[:,0,6]-v[:,0,5])[idx].mean(1),[.025,.975]))
for j in range(1,7):print(j,np.flatnonzero(d[:,0,j]<=0))
