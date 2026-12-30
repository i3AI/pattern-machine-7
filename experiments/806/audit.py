from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
 for off,n in enumerate((4,16)):
    X,Y,train=stream(k,n)
    out=np.load(here/f'out{k}_{n}.npy')
    def batch(m):
        return np.stack([np.einsum('ahnri,ahnrj->ahnij',x,y).reshape(m,2,n,16)/4 for x,y in train(m)])
    A=batch(1)[:,0];B=batch(2)
    full=np.concatenate([A,B[:,0]])
    def directions(P):
        v=P-P.mean(0)
        D=np.einsum('rni,rnj->nij',v[:,0],v[:,1])
        return np.linalg.eigh(D+D.transpose(0,2,1))[1][:,:,-1]
    for l,(s,t) in enumerate([(0,0),(0,0),(0,1),(1,0)]):
        i=4*off+l
        U,V=(A,A) if l==0 else (full,full) if l==1 else (B[:,s],B[:,t])
        P=directions(A if l==0 else full if s==0 else B[:,1])
        Q=directions(A if l==0 else full if t==0 else B[:,1])
        a=U[:,0];b=V[:,1];M=b.mean(0)
        z=np.einsum('rnfi,rnfj->rnij',X[:,s,0],Y[:,s,0]).reshape(192,n,16)/4
        x=((a-a.mean(0))*P).sum(2);y=((b-M)*Q).sum(2)
        w=np.linalg.solve(x.T@x+.05*len(x)*np.eye(n),x.T@y)
        for j,h in [(0,z),(3,np.roll(z,1,axis=1))]:
            ops=M+((((h-a.mean(0))*P).sum(2)@w)[:,:,None]*Q)
            assert np.allclose(out[l,:,j],X[:,t,1]@ops.reshape(192,n,4,4))
        assert np.allclose(out[l,:,1],X[:,t,1]@M.reshape(n,4,4))
        loss=np.square(out[l]-Y[:,t,1,None]).mean((2,3,4))
        assert np.allclose(loss.mean(0),r['cost'][i])
        for ex,j in zip(r['data'][i],[0,loss[:,0].argmax()]):
            assert ex['i']==j and np.array_equal(ex['pred'],out[l,j,:,ex['j']]) and np.array_equal(ex['truth'],Y[j,t,1,ex['j']])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([806,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for i in range(8):
 print(i,'lower',a[i,1:,1].round(4),'upper',a[i,1:,2].round(4),'failed', [np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,5)])
for i in [0,4]:
 e=v[:,i+1,0]-v[:,i,0]
 print('retention',np.quantile(e[idx].mean(1),[.025,.975]),e)
