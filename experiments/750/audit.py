from run import *
from pm7.integrated.r749 import unit as old
from pm7.integrated.r750 import unit
assert old.infer is unit.infer and old.group is unit.group
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
data=json.loads((here.parent/'581/digits.txt').read_text())
assert len(np.unique(data['indices']))==12*3072
for k,r in enumerate(rows):
    I,L,V,Q,idx,rng=stream(k);assert len(set(idx))==312 and np.array_equal(r['idx'],idx)
    assert np.array_equal(Q,np.load(here/f'mask{k}.npy')) and np.array_equal(V,np.load(here/f'visible{k}.npy'))
    assert np.all(np.sort(Q,axis=1)==np.arange(196))
    state=prepare(k,I,V);initial,B,U,R,g,sd=state;mu,O,F,C=initial
    assert np.array_equal(g,r['tag']) and np.allclose(U.T@U,np.eye(72))
    for G in [F,O]:assert np.isclose(np.trace(C@G),1)
    sh=rng.permutation(g);ids=L[24:216]
    assert np.array_equal(sh,r['shuffled'])
    P=np.load(here/f'pred{k}.npy');M=np.load(here/f'menu{k}.npy')
    for j,(q,x,p) in enumerate(zip(Q,I[216:],P)):
        err=((p-x)**2)[:,q[16:]].mean(1)
        ms=q[16:192].reshape(22,8)
        loss=np.stack([x[ms].max(1)-x[ms[np.arange(22),y[ms].argmax(1)]] for y in p])
        assert np.allclose(M[j],loss) and np.allclose(s[k,j],np.stack([err,loss.mean(1)]))
        if j%24==0:
            ix=q[:16];obs=x[ix];guess,_=query(state,sh,(ids+1)%10,obs,ix,(L[j+216]+2)%10)
            assert np.allclose(guess[[0,1,2,3,4,7]],p[[0,1,2,3,4,7]])
            post=[];odds=[]
            for K in [F,O]+[old.kernel(B[g==t],C) for t in np.unique(g)]:
                d,A=np.linalg.eigh(K);Z=A*np.sqrt(d.clip(0));W=U[ix]@Z
                G=np.eye(72)+2*W.T@W;b=2*W.T@((obs-mu[ix])/sd)
                w=np.linalg.solve(G,b);post.append(U@Z@w*sd+mu)
                odds.append(.5*w@b-np.log(np.diag(np.linalg.cholesky(G))).sum())
            w=np.exp(odds-np.max(odds));assert np.allclose(w@post/w.sum(),p[0])
    assert np.allclose(s[k].mean(0),r['cost']) and r['data'][1]['j']==s[k,:,0,0].argmax()
    for o in r['data']:
        j=o['j'];assert np.array_equal(I[216+j],o['x']) and np.array_equal(Q[j],o['q']) and np.array_equal(P[j],o['p'])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([750,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(6),a[:,:,1:4].round(6))
print([len(set(r['tag'])) for r in rows],np.mean([r['purity'] for r in rows],0))
for i in range(2):
 for j in [1,2,4,5,6]:print(i,j,np.flatnonzero(d[:,i,j]<=0))

