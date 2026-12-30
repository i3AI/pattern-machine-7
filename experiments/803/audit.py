from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
errors=[];collateral=[]
for k,r in enumerate(rows):
    u,pos,order,sh=restore(k)
    B,P,pred,Y,train,states=[np.load(here/f'{z}{k}.npy') for z in ['b','plans','pred','y','train','state']]
    for d,(key,world,batches,tests) in enumerate(adapt_jobs(k)):
        for j,job in enumerate(batches):
            b=train[8*d+j];a,x,y=collect(job,b,order,pos,world)
            assert (np.isfinite(x[::4]).sum(1)==4).all() and (np.isfinite(y).sum(1)==24).all()
            assert np.array_equal(x.reshape(-1,4,64)[:,1:],y.reshape(-1,4,64)[:,:-1],equal_nan=True)
        for h,(job,task) in enumerate(tests):
            l=2*d+h;S,ids,base,x,p,q,T,opt,mask,noise=job
            A,f,t,w=task
            assert ((p==key).sum(2)==1-h).all() and ((P[l]==key).sum(2)==1-h).all()
            assert (P[l,:,:,:,None]==A[:,None]).any(3).all()
            sel=B[l,:,:,:4].astype(int);obs=B[l,:,:,4:8].astype(int)
            assert np.array_equal(B[l,:,:,8:12],x[np.arange(128)[:,None,None],obs])
            assert (np.diff(np.sort(obs,axis=2),axis=2)>0).all()
            path=np.concatenate([P[l],w[:,None]],1)
            def apply(p,z):
                a,b=np.broadcast_to(z.transpose(2,0,1)[:,:,None,:],(2,len(p),p.shape[1],z.shape[1])).copy()
                for m in p.transpose(2,0,1)[::-1]:
                    o=order[m][:,:,None];dr,dc=world[m].transpose(2,0,1)
                    olda,oldb=a,b
                    a,b=np.where(o==12,a,np.where(o>=8,b,a)+dr[:,:,None]),np.where(o==12,np.where(a%2,7-b,b),np.where(o>=8,7-a,b)+dc[:,:,None])
                    a,b=np.where(dr[:,:,None]==99,7-olda,a),np.where(dr[:,:,None]==99,oldb,b)
                return np.stack([a,b],-1)
            z=apply(path,pos[f])
            assert np.array_equal(z[:,-1],pos[t]) and np.array_equal(z[:,:-1],Y[l])
            loc=apply(p,pos[q,None])[:,:,0]+base
            assert np.array_equal(T,S[ids[:,None],loc[:,:,0],loc[:,:,1]])
            e=T.max(1)[:,None]-np.take_along_axis(T,B[l,:,:,12:].argmax(2),1)
            loss=np.minimum(1,np.linalg.norm(Y[l]-pos[t][:,None],axis=3)/7).mean(2)
            for i,er in enumerate([e,loss]):
                assert np.allclose(er.mean(0),s[k,l*2+i])
                for ex,j in zip(r['data'][l*2+i],[0,er[:,0].argmax()]):
                    assert ex['t']==j and np.array_equal(ex['pred'],pred[l,j] if i else B[l,j,:,12:])
                    assert np.array_equal(ex['y'] if i else ex['true'],Y[l,j] if i else T[j])
        T=states[8*d:8*d+8];other=np.arange(13)!=key
        assert (np.linalg.det(Repair(u).T)>0).all()
        ref=pos+sh[key] if d else np.stack([7-pos[:,0],pos[:,1]],1)
        dist=((ref[:,None]-pos)**2).sum(2)
        target=np.where(dist.min(1)==0,dist.argmin(1),-1)
        dist=(((u.frame.x@T[:,key])[:,:,None,:2]-u.frame.z)**2).sum(3)
        errors.append((np.where(dist.min(2)<=u.frame.radius2,dist.argmin(2),-1)!=target).mean(1))
        collateral.append((np.linalg.norm(T[:,other]-u.frame.T[other],axis=(2,3))>.001).sum(1))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([803,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print('endpoint error',np.array(errors).reshape(12,2,8).mean(0),'collateral',np.array(collateral).reshape(12,2,8).mean(0))
print(v.mean(0).round(5));print(a[:2,1:,1:3].round(5));print('frozen',a[2:,1,1:3])
for i in [0,1]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
for m in [0,4,5]:
 for i in range(8):
    D=v[:,i]-v[:,i,m,None]
    print(m,i,np.quantile(D[idx].mean(1),[.025,.975],0).round(4) if i<2 else np.quantile(D[:,1][idx].mean(1),[.025,.975]),np.flatnonzero(D[:,1]<0))
