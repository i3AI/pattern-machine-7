from run import *
from pm7.integrated.r525.preserve import add,patches
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
rows=json.loads((here/'results.json').read_text())
assert len(set(np.ravel(meta['indices'])))==12*112
assert not set(np.ravel(meta['indices']))&set(np.ravel(json.loads((here.parent/'524/digits.txt').read_text())['indices']))
for k,r in enumerate(rows):
    y,v=world(k);X=patches(y);Y=y.reshape(len(y),-1)
    check(np.array(meta['labels'][k])>=5,(np.arange(112)>=48)&(np.arange(112)<88))
    pairs=[frozenset(tuple(a[-2:]) for a in u) for u in v]
    assert len(set(pairs[:24]))==12 and len(set(pairs[24:40]))==16 and not set(pairs[:24])&set(pairs[24:40])
    assert set(pairs[:24])==set(pairs[48:]) and len(set(pairs[40:48]))==8
    for j,arr in enumerate(v):
        frame=np.zeros((28,28))
        for idx,a,b,i,l in arr:
            ids=np.ix_((np.arange(14)+a+7*i)%28,(np.arange(14)+b+7*l)%28)
            frame[ids]=np.maximum(frame[ids],images[k,idx]/255)
        check(frame,y[j*24+7])
    ex={e['t']:e for e in r['samples']}
    costs=[];dist=[]
    for t,p,H,current in stream(y,k):
        if t==577:frozen=H[:2].copy()
        assert np.array_equal(frozen,H[:2])
        costs.append(((p-Y[t+1])**2).mean(2))
        dist.append(np.array([np.min(np.linalg.norm(H-row,axis=-1),axis=2) for row in np.eye(9)[np.arange(9)!=4]]).mean(0))
        if t not in ex:continue
        e=ex[t]
        for key,val in [('prev',y[t-1]),('x',y[t]),('target',y[t+1]),('out',p),('cost',costs[-1]),('maps',H),('current',current)]:check(e[key],val)
        for i in (0,6,15):
            ids=(np.arange(784).reshape(28,28)[i//4*7:i//4*7+7,i%4*7:i%4*7+7]).flatten()
            fit=np.linalg.lstsq(np.vstack([X[t-1,ids],np.eye(9)]),np.r_[Y[t,ids],np.zeros(9)],rcond=None)[0]
            check(fit,current[i]);check(p[0,3,ids],np.clip(X[t,ids]@fit,0,1))
        for b in range(3):
            for j,maps in enumerate(H[b]):
                err=((X[t-1]@maps.T-Y[t,:,None])**2).reshape(28,28,-1)
                cost=sum(np.roll(err,(u,v),axis=(0,1)) for u in range(-3,4) for v in range(-3,4)).reshape(784,-1)
                val=np.clip(X[t]@maps.T,0,1)
                assert ((cost-cost.min(1,keepdims=True)<1e-9)&(abs(val-p[b,j,:,None])<1e-8)).any(1).all()
    for a,key in [(costs,'cost'),(dist,'distance')]:
        check(np.concatenate([u.mean(0) for u in np.split(a,[16*22,24*22])]),r[key])
    if k==0:
        alt=y.copy();alt[578:]=0
        check(next(stream(alt,k))[1],r['samples'][0]['out'])
        # Verify marginal loss if each filter is removed, using direct pixel residuals.
        for i in (36,100,554):
            u=X[i,:49];v=Y[i+1,:49]
            M=np.column_stack([u,v]);bank=frozen[1,0]
            cand=np.linalg.lstsq(np.vstack([u,np.eye(9)]),np.r_[v,np.zeros(9)],rcond=None)[0]
            result=add(bank,cand,(M.T@M).reshape(1,-1))
            want=np.min(((u@bank.T-v[:,None])**2).mean(0))
            want=min(want,np.mean((u@cand-v)**2))
            check(((u@result.T-v[:,None])**2).mean(0).min(),want)
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([525,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);check(s['cost'],c.mean(0))
for i,j in np.ndindex(9,6):
    v=c[:,i,j];a=v-c[:,i,0]
    for key in ['absolute','effects']:
        if key=='effects' and min(v)==0:assert s[key][i][j] is None;continue
        d=a if key=='absolute' else 100*a/v
        check(s[key][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
check(s['distance'],np.mean([r['distance'] for r in rows],0));print('verified data, splits, frozen copies, local fits, scores, examples and intervals')

# Cross-check the eviction rule with 128 patches, using raw pixel errors.
for i in [0,1,2]:
    mats=np.concatenate([X[:128,:49],Y[1:129,:49,None]],axis=2)
    old=frozen[1,i]
    candidate=frozen[0,(i+1)%3,0]
    merged=np.vstack([old,candidate])
    result=add(old,candidate,(mats.transpose(0,2,1)@mats).reshape(128,100))
    def total(bank):
        return (((mats[:,:,:9]@bank.T-mats[:,:,9:])**2).mean(1)).min(1).sum()
    check(total(result),min(total(np.delete(merged,j,axis=0)) for j in range(17)))
print('verified full eviction objective against direct deletion')
