from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');exact=[];cal=[]
for k,r in enumerate(rows):
    _,order,pos,shifts=actions(k,8);A,f,t,draw,w=tasks(k,pos,order,shifts)
    P,pred,Y,loss=[np.load(here/f'{key}{k}.npy') for key in ['plans','pred','y','loss']]
    paths=np.concatenate([P,w[:,None]],1)
    assert (paths[:,:,:,None]==A[:,None]).any(3).all()
    assert (np.diff(np.sort(A,2),axis=2)>0).all() and (t[:,0]!=t[:,1]).all()
    work,hits,table,counts=[np.load(here/f'{key}{k}.npy') for key in ['work','hits','table','counts']]
    assert np.array_equal(work.mean(0),r['work']) and work.max()<=156 and hits.min()>=0
    assert counts.sum()==4096*5
    assert all(len(set(c[c>=0]))==32 for c in table[:3])
    assert (hits<=work).all() and (hits[:,4:]==0).all()
    assert (work[:,6]==156).all() and ((work[:,:5]+hits[:,:5])%18==0).all()
    assert set(table[1][table[1]>=0])==set(np.where(table[3]>=0)[0][np.argsort(-counts[table[3]>=0],kind='stable')][:32])
    print(k,r['groups'],(table>=0).sum(1),work.mean(0).round(1))
    u,v=np.broadcast_to(pos[f].transpose(2,0,1)[:,:,None,:],(2,256,8,2)).copy()
    for key in paths.transpose(2,0,1)[::-1]:
        op=order[key][:,:,None];dr,dc=shifts[key].transpose(2,0,1)
        u,v=np.where(op==12,u,np.where(op>=8,v,u)+dr[:,:,None]),np.where(op==12,np.where(u%2,7-v,v),np.where(op>=8,7-u,v)+dc[:,:,None])
    z=np.stack([u,v],-1)
    assert np.array_equal(z[:,-1],pos[t]) and np.array_equal(z[:,:-1],Y)
    e=np.minimum(1,np.sqrt(((Y-pos[t][:,None])**2).sum(-1))/7).mean(2)
    assert np.allclose(e,loss) and np.allclose(e.mean(0),s[k,0])
    assert np.isfinite(pred).all()
    exact.append((e==0).mean(0));cal.append(np.abs(pred-e).mean(0))
    for obs,i in zip(r['data'][0],[0,e[:,0].argmax()]):
        for name,Z in [('options',A),('plans',P),('pred',pred),('y',Y),('loss',loss),('goal',pos[t])]:
            assert np.array_equal(obs[name],Z[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([801,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,s)
print(v.mean(0));print(np.mean(exact,0),np.mean(cal,0));print(a[0])
W=np.array([r['work'] for r in rows]);print(W.mean(0));print(np.quantile((W-W[:,:1])[idx].mean(1),[.025,.975],0))
for j in range(1,7):print(j,np.flatnonzero(d[:,0,j]<=0))
