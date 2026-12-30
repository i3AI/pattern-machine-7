from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
errors=[];collateral=[]
for k,r in enumerate(rows):
    u,pos,order,sh=restore(k)
    B,P,pred,Y=[np.load(here/f'{z}{k}.npy') for z in ['b','plans','pred','y']]
    costs=[]
    for l,(world,models,job,task,c) in enumerate(adapt_jobs(k)):
            for field,val in c.items():assert np.array_equal(r['contexts'][l][field],val)
            assert c['conf'].sum()==(2 if l<6 else 0)
            v=c['v'];bits=c['bits'];H=c['H'];L=c['learned']
            assert np.array_equal(v[8:],np.sign(abs(np.diff(bits[:,:9])).sum(1)-4))
            assert np.array_equal(H[0,:8],L[:8,8:]@v[8:]>0)
            assert np.array_equal(H[0,8:],L[8:,:8]@v[:8]>0)
            assert np.array_equal(c['forecast'],(bits[:,8]+H[:,8:])%2)
            clock=(c['forecast']!=bits[:,9])
            if l<6:
                for flag in (True,False):
                    errors.append([(H[:,:8]!=c['on'][:8])[:,c['on'][:8]==flag].mean(1),clock[:,c['on'][8:]==flag].mean(1)])
            S,ids,base,x,p,q,T,opt,mask,noise=job
            A,f,t,w=task
            assert (P[l,:,:,:,None]==A[:,None]).any(3).all()
            sel=B[l,:,:,:4].astype(int);obs=B[l,:,:,4:8].astype(int)
            assert np.array_equal(B[l,:,:,8:12],x[np.arange(128)[:,None,None],obs])
            assert (np.diff(np.sort(obs,axis=2),axis=2)>0).all()
            path=np.concatenate([P[l],w[:,None]],1)
            def apply(p,z):
                a,b=np.broadcast_to(z.transpose(2,0,1)[:,:,None,:],(2,len(p),p.shape[1],z.shape[1])).copy()
                for m in p.transpose(2,0,1)[::-1]:
                    o=order[m][:,:,None];dr,dc=world[m].transpose(2,0,1)
                    a,b=np.where(o==12,a,np.where(o>=8,b,a)+dr[:,:,None]),np.where(o==12,np.where(a%2,7-b,b),np.where(o>=8,7-a,b)+dc[:,:,None])
                return np.stack([a,b],-1)
            z=apply(path,pos[f])
            assert np.array_equal(z[:,-1],pos[t]) and np.array_equal(z[:,:-1],Y[l])
            loc=apply(p,pos[q,None])[:,:,0]+base
            assert np.array_equal(T,S[ids[:,None],loc[:,:,0],loc[:,:,1]])
            e=T.max(1)[:,None]-np.take_along_axis(T,B[l,:,:,12:].argmax(2),1)
            loss=np.minimum(1,np.linalg.norm(Y[l]-pos[t][:,None],axis=3)/7).mean(2)
            for i,er in enumerate([e,loss]):

                for ex,j in zip(r['data'][l*2+i],[0,er[:,0].argmax()]):
                    assert ex['t']==j and np.array_equal(ex['pred'],pred[l,j] if i else B[l,j,:,12:])
                    assert np.array_equal(ex['y'] if i else ex['true'],Y[l,j] if i else T[j])
            costs.append([e.mean(0),loss.mean(0),clock.mean(1)])
    assert np.allclose(s[k],np.vstack([np.mean(costs[:6],0),costs[-1]]))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([805,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print('changed then stable slide direction and clock error',np.array(errors).reshape(-1,2,2,6).mean(0))
print(v.mean(0).round(5));print(a[:3,1:,1:3].round(5));print(a[3:,[1,4],1:3].round(5))
for i in range(3):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
