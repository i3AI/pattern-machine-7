from run import *
R=load(468)
assert [z['seed'] for z in R]==list(range(43200,43220))
mass=[];early=[];first=[];stable=[];drop=[]
for z,r,b in zip(R,load(467),load(466)):
    p=np.array(z['pred']);x=np.array(z['x']);y=np.array(z['y']);trace=np.array(z['trace'])
    assert z['x']==r['x'] and z['y']==r['y'] and np.array_equal(p[:,4:],np.array(r['pred'])[:,3:])
    dur=np.array(r['durations']);start=np.cumsum(dur)[:-1]
    assert np.array_equal(np.where(np.array(r['alarms'])[:,4])[0],start) and not np.array(r['alarms'])[:,3].any()
    for j in range(4):
        bank=np.array(b['saved'])
        if j==1:bank=bank[:0]
        if j==3:
            perm=np.roll(np.eye(8),3,axis=1)
            bank=perm@bank@perm.T
        # Information form. Accumulate precision and precision times mean.
        A=np.eye(8)[None]*8;B=np.zeros_like(A);post=np.ones(1)
        fresh=np.stack([8*np.eye(8)]+[50*np.eye(8)]*len(bank))
        for k,(u,v) in enumerate(zip(x,y)):
            prev=np.linalg.solve(A[0],B[0])
            P=np.concatenate([A,fresh])
            D=np.concatenate([B,np.zeros((1,8,8)),50*prev@bank])
            H=np.linalg.solve(P,np.broadcast_to(u,(len(P),8))[:,:,None])[:,:,0]
            out=np.einsum('hi,hij->hj',H,D)
            prior=np.concatenate((post*51,np.ones(len(fresh))/len(fresh)))/52
            assert np.max(abs(prior@out-p[k,j]))<1e-6
            variance=.04+H@u
            loglik=np.log(np.maximum(1e-300,prior))-4*np.log(variance)-np.linalg.norm(out-v,axis=1)**2/(2*variance)
            weight=np.exp(loglik-loglik.max());weight/=weight.sum()
            best=np.argsort(-weight,kind='stable')[:1 if j==2 else 4]
            new=weight[len(post):].sum();post=weight[best]/weight[best].sum()
            assert np.max(np.abs(trace[k,j]-[new,1-weight[best].sum(),post[0]]))<1e-6
            A=P[best]+25*np.outer(u,u);B=D[best]+25*np.outer(u,v)
    order=np.array(z['order']);L=((p-y[:,None])**2).mean(2)
    groups=np.split(L,start);a=np.stack([q[1:8].mean(0) for q in groups[1:]])
    assert np.allclose(a,z['early']);early.append(a)
    m=np.array([groups[0].mean(0),L[48:].mean(0),L[start].mean(0),a[order<3].mean(0),a[order==3].mean(0),np.concatenate([q[16:] for q in groups[1:]]).mean(0)])
    assert np.allclose(m,z['means']) and all(score(m,0))==z['passes'] and all(score(m,2))==z['single']
    assert (m[1,0]<=.90*m[1,2])==z['advantage'] and (m[1,2]<=1.1*m[1,0])==z['tie']
    first.extend(trace[start,:,0]);stable.extend(np.concatenate([q[16:,:,0] for q in np.split(trace,start)[1:]]))
    drop.extend(trace[:,:,1])
    print(z['seed'],np.where(~np.array(z['tests']))[0],m[1,:3].round(4),flush=True)
for k in ['passes','tests','single','advantage','tie']:print(k,np.sum([z[k] for z in R],0))
m=np.array([z['means'] for z in R]);print(m.mean(0).round(5),m.std(0).round(5))
print('fresh',np.mean(first,0),np.mean(stable,0),'drop',np.mean(drop,0))
a=np.concatenate(early);order=np.concatenate([z['order'] for z in R])
for h in (order<3,order==3):
    print(h.sum(),(a[h,0]<a[h,1]-1e-9).sum(),(a[h,0]>a[h,1]+1e-9).sum())
