from run import *
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    for l,N in enumerate([16,64]):
        x,g,y,noise,explore,perms=world(k,N)
        loss,correct,acts=scores[k,l]
        assert np.all(acts[:1536]==explore[:1536,None])
        assert (correct[:,[1,5]]==-1).all() and (correct[512:,4]==1).all()
        assert np.allclose(correct[2560:].mean(0),row['acc'][l])
        for j in range(6):
            G=np.eye(12)*.01;B=np.zeros((12,7))
            C=G.copy();D=B[:,1:].copy()
            for t in range(0,4608,N):
                i=t+np.arange(N)
                f=np.linalg.solve(G[:,:],B[:,:1])
                w=np.linalg.solve(C,D)
                pred=x[i]@np.column_stack([f,w])
                v=(y[i]*g[i,None]).sum(-1)
                pick=(pred*g[i,None]).sum(-1).argmax(1)
                assert np.allclose(loss[i,j],v.max(1)-v[np.arange(N),pick])
                if t>=1536:assert np.array_equal(pick,acts[i,j])
                a=acts[i,j].astype(int)
                u=x[i,a];z=y[i,a]+noise[i]
                G+=u.T@u;B[:,0]+=u.T@z[:,0]
                if t<512:continue
                perm=perms[(t-512)//N];r=z[perm,1:]
                assert np.allclose(r.sum(0),z[:,1:].sum(0))
                if j in [0,1]:
                    if t==512:cg=np.eye(12)*.01;cb=np.zeros((12,6))
                    q=np.linalg.solve(cg,cb)
                    cg+=np.outer(u.sum(0),u.sum(0))/N
                    cb+=np.outer(u.sum(0),r.sum(0))/N
                    if j==1:C=cg;D=cb
                if j in [0,2,3,4]:
                    if j in [0,2]:match=(2*(u@(q if j==0 else w))@r.T-(r*r).sum(1)).argmax(1)
                    elif j==3:match=np.arange(N)
                    else:match=perm.argsort()
                    assert np.array_equal(perm[match]==np.arange(N),correct[i,j])
                    C+=u.T@u;D+=u.T@r[match]
                for ex in row['data'][l]:
                    pos=ex['t']-t
                    if 0<=pos<N:
                        assert np.allclose(ex['p'][j],pred[pos]) and np.allclose(ex['y'],y[t+pos])
                        assert ex['true']==perm.argsort()[pos] and ex['pick'][j]==a[pos]
                        if j in [0,2,3,4]:assert ex['matched'][j]==match[pos]
        ts=np.arange(4608)
        for h,mask in enumerate([(ts>=256)&(ts<512),(ts>=1536)&(ts<2560)&(ts%4!=0),(ts>=2560)&(ts%4==0),(ts>=2560)&(ts%4!=0)]):
            assert np.allclose(row['cost'][4*l+h],loss[mask].mean(0))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([725,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(6))
for i in [3,7]:
    print(a[i,:,1:3].round(6),np.quantile((v[:,i-1,0]-v[:,i-3,0])[idx].mean(1),.975))
    print([np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
    z=np.array([r['acc'][i//4] for r in rows])
    print(z.mean(0),np.quantile((z[:,0]-z[:,2])[idx].mean(1),[.025,.975]))
