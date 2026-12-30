from run import *
from pm7.integrated.r755.unit import key,normalize
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
diag=[]
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    def old(key):return np.load(here.parent/'754'/f'{key}{k}.npy')
    seq,age,noise,rand=load('time').T
    y=load('truth');p=load('pred');w=load('weights');a=load('actions')
    assert np.array_equal(load('first')[:,3],old('first')[:,0])
    assert np.array_equal(load('time'),old('time')) and np.array_equal(y,old('truth'))
    for name in ['actions','pred','weights','cuts']:
        assert np.array_equal(load(name)[:,3:],old(name)[:,[0,2,1]])
    assert np.array_equal(np.flatnonzero(age==0),r['starts'])
    assert np.array_equal(p.argmax(3),a)
    R=np.stack([y[:,h].max(1)[:,None]-y[np.arange(len(seq))[:,None],h,a[:,:,h]] for h in range(2)])
    m=((p[:,:,1]-y[:,None,1])**2).mean(2)
    for i,t in enumerate(slices(seq,age)):
        assert np.allclose(s[k,3*i:3*i+3],np.vstack([R[:,t].mean(1),m[t].mean(0)]))
        for o in r['data'][i]:
            j=o['i'];assert t[j] and np.allclose(o['pred'],p[j]) and np.allclose(o['true'],y[j]) and np.array_equal(o['pick'],a[j])
        assert np.isclose(R[0,j,0],R[0,t,0].max())
    if k<2:
        net,u,m,mu,D,F,C,xx,zz,yy,eps,ss,aa,log,rr=stream(k)
        sources=list(domains(k,net,u,m,mu,D,F))
        Z=np.concatenate([zz]+[q[1] for q in sources]);T=np.concatenate([yy,y]);eps=np.r_[eps,noise]
        A=np.concatenate([load('first'),a[:,:4]])
        keys=np.stack([key(b[:,0]) for b in Z.reshape(-1,8,2,4,72)])
    res=[]
    for l,logs in enumerate(r['logs']):
        slots=[];rng=np.random.default_rng([755,k]);b=0;gains=[];start=r['tstart'];back=start+r['starts'][64]//8
        if k<2:
            K=[];memory=[];fit=Unit(F,C,'Infer');lookup={t:(slot,sel) for t,slot,sel in logs}
            from pm7.integrated.r751.unit import Belief,kernel
            for t in range(len(keys)):
                J=np.arange(8*t,8*t+8)
                if t>=start:
                    forecast=fit.issue(Z[J].reshape(-1,72),t)[0]
                    assert np.allclose(forecast.reshape(8,2,4),p[J-8*start,l])
                ix=J,0,A[J,l,0];X=Z[ix];Y=T[ix]+eps[J]
                if t in lookup:
                    slot,sel=lookup[t]
                    if slot<48:
                        if slot==len(K):K.append(None);memory.append(None)
                        K[slot]=normalize(keys[b:t].mean(0));memory[slot]=fit.live.b.copy()
                    M=np.stack(K)
                    if l==2:M=np.roll(M,len(M)//2,axis=0)
                    if l==1:assert sel==list(range(len(M)))
                    else:assert set(sel)==set(np.argsort(-(M@keys[t]))[:(len(M)+1)//2])
                    fit.live=Belief(F);fit.other=Belief(kernel(np.stack(memory)[sel],C));b=t
                fit.live.step(X,Y)
                if fit.other is not None:fit.other.step(X,Y)
        b=0
        for i,(t,slot,sel) in enumerate(logs):
            assert slot==(i if i<48 else rng.integers(i+1))
            if len(slots)<48:slots.append(None)
            if slot<48:slots[slot]=(t+b)/2
            if t>=back:gains.append(np.mean(np.array(slots)[sel]<start))
            b=t
        res.append(np.mean(gains))
    diag.append(res)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([755,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0)[::3].round(5),v.mean(0)[1::3].round(5))
print('original machine share',np.mean(diag,0))
for i,j in [(10,1),(10,2),(10,3),(10,4),(10,5),(1,4),(15,3)]:
 print(i,j,a[i,j,:3].round(6),np.flatnonzero(d[:,i,j]<=0))
for i,j in [(10,4),(10,3),(1,4)]:
 x=d[:,i,j]-d[:,i,1];print('sample',i,j,x.mean(),np.quantile(x[idx].mean(1),[.025,.975]))

