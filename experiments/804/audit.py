from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
errors=[];collateral=[]
for k,r in enumerate(rows):
    u,pos,order,sh=restore(k)
    B,P,pred,Y=[np.load(here/f'{z}{k}.npy') for z in ['b','plans','pred','y']]
    for d,(key,world,models,tests,c) in enumerate(adapt_jobs(k)):
        for field,val in c.items():assert np.array_equal(r['contexts'][d][field],val)
        h=c['hidden'];G=c['G'];L=c['learned'];w=c['history']
        assert not c['v'][h].any()
        assert np.array_equal(L,(w.T@w/96>.5)&(abs(w.mean(0))<.8)[:,None]&(abs(w.mean(0))<.8)&~np.eye(8,dtype=bool))
        assert np.array_equal(c['H'][0,h],(L@c['v'])[h]>0)
        errors.append(c['H'][:,h]!=(d==0))
        collateral.append([(G&L).sum(),L.sum(),G.sum()])
        for h,(job,task) in enumerate(tests):
            l=2*d+h;S,ids,base,x,p,q,T,opt,mask,noise=job
            A,f,t,w=task
            assert ((p==key).sum(2)==1-h).all() and ((P[l]==key).sum(2)==1-h).all()
            assert (P[l,:,:,:,None]==A[:,None]).any(3).all()
            other=np.setdiff1d(c['keys'][c['hidden']],[key])
            assert not np.isin(A,other).any() and not np.isin(p,other).any()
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
                assert np.allclose(er.mean(0),s[k,l*2+i])
                for ex,j in zip(r['data'][l*2+i],[0,er[:,0].argmax()]):
                    assert ex['t']==j and np.array_equal(ex['pred'],pred[l,j] if i else B[l,j,:,12:])
                    assert np.array_equal(ex['y'] if i else ex['true'],Y[l,j] if i else T[j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([804,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print('hidden errors',np.array(errors).reshape(12,2,6,2).sum((0,3)),'links',np.array(collateral)[::2].sum(0))
print(v.mean(0).round(5));print(a[:2,1:,1:3].round(5));print(a[2:,[1,4],1:3].round(5))
for i in [0,1]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
