from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    X,Y,train,g,rules=stream(k,4)
    P,L,F,E=[np.load(here/f'{name}{k}.npy') for name in ['out','log','flags','e']]
    cases=list(extra(k,g,rules))[-1024:]
    assert np.array_equal(F,[c[2] for c in cases])
    T=np.stack([y[1,1,int(l[12])] for (_,y,_),l in zip(cases,L[-1024:])])
    v=L[:,:4];e=L[:,8:12];target=L[:,12].astype(int);s=L[:,13:].astype(int)
    assert (target[:,None]!=s).all() and (s[:,0]!=s[:,6]).all() and (s[:,1]==-1).all()
    for scalar in [False,True]:
        h=np.ones((2048,1)) if scalar else (v[:,:,None]*v[:,None,:]).reshape(2048,-1)
        Z=e[:,:,None]*h[:,None,:]
        G=np.zeros((4,4))
        for i in range(0,2048,32):
            A=Z[:i].transpose(1,0,2);B=A.transpose(0,2,1)
            W=np.linalg.solve(B@A+max(.05*i,.01)*np.eye(h.shape[1]),B@e[:i])
            for j in range(i,i+32):
                t=target[j];src=s[j];D=np.einsum('ij,ijk->ik',Z[j],W)
                a=G[:,t].copy();a[t]=-np.inf
                assert src[5 if scalar else 0]==a.argmax()
                if not scalar:
                    a=G.sum(1);a[t]=-np.inf
                    assert src[4]==a.argmax()
                if j>=1024:
                    for m in ([5] if scalar else [0,2,3,4,6]):
                        delta=e[j,src[m]]*(h[j]@W[src[0] if m==6 else src[m],:,t])
                        assert np.allclose(E[j-1024,m],[L[j,4+t]+delta,e[j,src[m]]])
                G+=(2*e[j]-D)*D*(1-np.eye(4))
    reg=T[:,:,0].max(1)[:,None]-T[np.arange(len(P))[:,None],P[:,:,:,0].argmax(2),0]
    err=np.mean((P-T[:,None])**2,(2,3))
    for m,mask in enumerate([np.ones_like(F),F,~F]):
        for h,H in enumerate([reg,err]):
            idx=2*m+h
            assert np.allclose(H[mask].mean(0),r['cost'][idx])
            z=np.flatnonzero(mask)
            for ex,j in zip(r['data'][idx],[z[0],z[H[z,0].argmax()]]):
                assert ex['i']==j and np.array_equal(ex['pred'],P[j]) and np.array_equal(ex['truth'],T[j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([808,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
print(a[:2,:,1:3].round(5))
print(a[2:,1,1:3].round(5))
for i in [0,1]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,7)])
