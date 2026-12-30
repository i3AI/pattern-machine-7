from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    _,u,m,_,_,vis,*_=world(k)
    assert np.array_equal(np.load(here/f'practice{k}.npy'),np.load(here.parent/'730'/f'choices{k}.npy')[:len(vis),:,0])
    x,M=tests(k);r,L=world746(k)
    h=np.hstack([feat(b,i) for b in x.transpose(1,0,2) for i in u[:2]])
    y=h@L;f=feat(x[:,-1],u[0])@m
    states=np.load(here/f'states{k}.npy')
    assert np.allclose(states.transpose(0,1,3,2)@states,np.eye(6))
    assert np.allclose(row['cost'],s[k].mean(1))
    pred=np.load(here/f'pred{k}.npy')
    for t,p in enumerate(pred):
        for i,B in enumerate(M):
            value=(y[:,None]*B).sum(-1)
            out=p[:,:,6:]@B.transpose(0,2,1)
            pick=out.argmax(2)
            reg=value.max(1)[:,None]-value[np.arange(len(x))[:,None],pick]
            assert np.allclose(reg,s[k,5*t+i])
            pair=row['data'][3*t+i]
            assert pair[1]['j']==reg[:,0].argmax()
            for o in pair:
                j=o['j']
                for key,data in [('x',x),('menu',B),('pred',out),('true',value),('out',p)]:
                    assert np.allclose(o[key],data[j])
                assert np.allclose(o['target'],np.r_[f[j],y[j]])
                for l in range(3):assert np.allclose(o['msg'][l],o['z']@states[48*(t+1),l])
        assert np.allclose(s[k,t*5+3],((p[:,:,6:]-y[:,None])**2).mean(-1))
        assert np.allclose(s[k,t*5+4],((p[:,:,:6]-f[:,None])**2).mean(-1))
    if k==0:
        net=practice(k)[0];bank=Bank();q=np.random.default_rng([746,k,3]);raw=[]
        for t in range(96):
            z,a,g,b=train(r,net,u,m,L,t);perm=q.permutation(128)
            for i,E in enumerate(states[t]):
                w,mu=bank.fit(E);out=z@E@w+mu
                d=(g-out[:,:6])@w[:,:6].T/6
                delayed=np.stack([(b[j]-out[j,6+c])*w[:,6+c] for j,c in enumerate(a)])
                if i!=1:d+=delayed if i==0 else delayed[perm]
                step=np.einsum('ni,nj->ij',z-z.mean(0),d)/128
                assert np.allclose(np.linalg.qr(E+.2*step)[0],states[t+1,i])
            bank.learn(z,a,g,b);raw.append((z,a,b))
        Z,A,Y=[np.concatenate(v) for v in zip(*raw)]
        for E in states[-1]:
            w,mu=bank.fit(E)
            for c in range(24):
                X=Z[A==c]@E;T=Y[A==c];D=X-X.mean(0)
                v=np.linalg.solve(D.T@D+np.eye(6),D.T@(T-T.mean()))
                assert np.allclose(v,w[:,6+c]) and np.isclose(T.mean()-X.mean(0)@v,mu[6+c])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([746,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(5))
print('combined',a[7,:,1:4].round(5))
for j in range(1,v.shape[-1]):print(j,np.flatnonzero(d[:,7,j]<=0))
for i in [0,4]:
 x=v[:,i+5]-v[:,i]
 print('delta',x.mean(0).round(4),np.quantile(x[idx].mean(1),[.025,.975],axis=0).round(4))

