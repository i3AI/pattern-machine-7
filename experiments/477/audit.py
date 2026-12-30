from run import *
def renew(ds,age):
    d=np.array(ds or [1]);first=d[d>=age]-age+1
    if len(first)==0:first=np.array([1])
    pm=np.zeros((12,12));pm[0,0]=1
    for h in range(1,12):
        for length,n in zip(*np.unique(d,return_counts=True)):
            if length>h:pm[h,0]+=n/len(d)
            else:pm[h,1:]+=n/len(d)*pm[h-length,:11]
    ans=np.zeros((3,12))
    for j,h in enumerate(H):
        ans[j,0]=(first>h).mean()
        if min(first)<=h:ans[j,1:]=pm[h-first[first<=h],:11].sum(0)/len(first)
    return ans
H=[2,6,11]
from itertools import combinations
class Check:
    def __init__(self,ch,k):
        self.k=k
        self.U=np.tile(8*np.eye(8),(8,1,1));self.V=np.zeros((8,8))
        self.bank=[(np.tile(u,(8,1,1)),v,np.full(8,n),w) for (u,v,n),w in ch.bank] if k!=4 else []
        self.anchor=self.pending=self.x=None;self.buf=[]
    def matrix(self):
        w=np.linalg.solve(self.U,self.V.T[...,None])[...,0].T
        self.props=np.stack([w,np.zeros_like(w),*[w@t[3] for t in self.bank]])
        self.prior=np.r_[51.,np.ones(1+len(self.bank))/(1+len(self.bank))]/52
        return np.einsum('i,ijk->jk',self.prior,self.props)
    def observe(self,y,mask):
        x=self.x;self.x=y
        if x is None:return
        valid=mask if self.k!=2 else np.ones(8,bool)
        vn=np.linalg.solve(self.U,np.tile(x,(8,1))[...,None])[...,0]@x
        var=.04+np.vstack([vn,np.full(8,x@x/8),np.full((len(self.bank),8),x@x/50)])
        scores=np.log(self.prior)-.5*((np.log(var)+(y-x@self.props)**2/var)*valid).sum(1)
        j=scores.argmax()
        if j:
            self.U=np.tile((8 if j==1 else 50)*np.eye(8),(8,1,1))
            self.V=np.einsum('ijk,ki->ji',self.U,self.props[j])
        self.U[valid]+=25*np.outer(x,x)
        self.V[:,valid]+=25*np.outer(x,y[valid])
        if self.k>=3:return
        if np.logaddexp.reduce(scores[1:])>scores[0]:
            self.anchor=self.props[0];self.pending=self.buf[-34:-2] if len(self.buf)>=34 else [];self.buf=[]
        if self.anchor is None:return
        self.buf.append((x@self.anchor,y,mask if self.k!=1 else np.ones(8,bool)))
        if len(self.buf)==2 and self.pending:
            A,B,M=map(np.stack,zip(*self.pending))
            xx=np.array([A[m].T@A[m] for m in M.T]);xy=A.T@np.where(M,B,0);n=M.sum(0)
            def fit(U,V,N):return np.linalg.solve(U+.001*np.maximum(1,N)[:,None,None]*np.eye(8),V.T[...,None])[...,0].T
            best=None
            for i,j in combinations(range(6),2):
                u,v,c=[a+b for a,b in zip(self.bank[i][:3],self.bank[j][:3])]
                w=fit(u,v,c);cost=0.
                for l in (i,j):
                    delta=(w-self.bank[l][3]).T
                    cost+=np.sum(delta*(self.bank[l][0]@delta[...,None])[...,0])
                if best is None or cost<best[0]:best=cost,i,j,(u,v,c,w)
            _,i,j,item=best
            self.bank[i]=item;del self.bank[j];self.bank.append((xx,xy,n,fit(xx,xy,n)))

R=load(477);assert [q['seed'] for q in R]==list(range(43200,43220))
for r,v,z,a,q in zip(*map(load,[463,465,470,476]),R):
    ch=prev.prev.prev.prefix(r,v,z)
    s,mask,y,d,dur=prev.world(q['seed']);I=np.array(a['I']);ix=np.repeat(np.arange(len(d)),d)
    truth=matrices(q['seed'],dur)
    # Check every matrix by rebuilding the actual sensor path.
    rng=np.random.default_rng([q['seed'],475])
    rng.normal(size=(2,8,8));rng.integers(36,69,20)
    states=[rng.normal(size=8)];rng.normal(size=(4,8,8))
    for w in truth[1:]:
        states.append(states[-1]@w+.2*rng.normal(size=8))
    rng.integers(3,7,len(d));rng.integers(7,12,sum(dur[9:13]))
    assert np.allclose(np.repeat(states,d,axis=0)+.2*rng.normal(size=s.shape),s,atol=1e-12,rtol=0)
    assert np.allclose(truth.transpose(0,2,1)@truth,.96*np.eye(8))
    if q['seed']==43200:
        orig=load(475)[0]
        full=Reader(ch,['Both']);got=[]
        ids=set(I)
        for i,x in enumerate(s):
            full.step(x)
            if i in ids:got.append(full.forecast()[:4,0])
        assert np.allclose(got,np.array(orig['pred'])[:,:,0],atol=1e-7)
        assert np.allclose(full.models[0].maps(),orig['banks'][0])
        del orig
        altered=s.copy();altered[~mask]=1e6;clone=y.copy();y[:]=1e6
        pert=learn(ch,np.where(mask,altered,np.nan),I,np.zeros_like(truth),ix)[0]
        y=clone
    starts=np.array(q['flags']);assert q['flags']==a['flags']
    models=[Check(ch,j) for j in range(5)]
    p=np.array(a['pred']).copy();p=np.concatenate([p,p[:,:,[0]]],axis=2)
    def stats(a,b):
        count=mask[a:b].sum(0)
        return np.where(mask[a:b],s[a:b],0).sum(0)/np.maximum(count,1),count>0
    last=None
    for n,(start,end) in enumerate(zip(starts,np.r_[starts[1:],len(s)])):
        mats=[m.matrix() for m in models]
        priors=[np.zeros(8) if m.x is None else m.x@w for m,w in zip(models,mats)]
        for k in range(np.searchsorted(I,start),np.searchsorted(I,end)):
            i=I[k];x,ct=stats(start,i+1)
            assert np.array_equal(ct,a['seen'][k])
            prob=renew(np.diff(starts[max(0,n-24):n+1]).tolist(),i-start+1)
            W=np.stack([*mats,truth[ix[i]]])
            inp=np.where(ct,x,np.stack([*priors,np.zeros(8) if last is None else last@W[-1]]))
            out=np.stack([np.einsum('ij,ijk->ik',inp,np.linalg.matrix_power(W,t)) for t in range(12)])
            p[k,:,:6]=np.concatenate([np.einsum('hn,nmk->hmk',prob,out),out[[1,0]]])
        if end==len(s):break
        x,ct=stats(start,end)
        last=np.where(ct,x,0 if last is None else last@truth[ix[end-1]])
        for m,prior in zip(models,priors):m.observe(np.where(ct,x,prior),ct)
    if q['seed']==43200:assert np.allclose(pert[:,:,:5],p[:,:,:5],atol=1e-6)
    banks=[[entry[3] for entry in model.bank] for model in models[:3]]
    assert np.allclose(banks,q['banks'],atol=1e-6)
    level=[]
    for w in banks:
        bank=np.stack([np.zeros((8,8)),*w]);levels=[]
        for h in z['probes']:
            u=np.array(h['u']);targets=np.array(h['v']);errs=[]
            for t in range(3,9):
                scores=((u[:,None,t-3:t-1]@bank-u[:,None,t-2:t])**2).sum((2,3))
                idx=scores.argmin(1)
                errs.append(((np.einsum('ni,nij->nj',u[:,t-1],bank[idx])-targets[:,t])**2).mean())
            levels.append(np.mean(errs))
        level.append(levels)
    old=np.array(z['level'])[:,2]
    assert np.allclose(old,q['old']) and np.allclose(level,q['level'])
    idx=ix[I];target=y[np.column_stack([I+2,I+6,I+11,d.cumsum()[idx],I])]
    assert np.array_equal(target,a['target'])
    j=np.searchsorted(dur.cumsum(),idx,side='left');pos=idx-np.r_[0,dur.cumsum()][j]
    sample=np.concatenate([np.flatnonzero(j==k)[:6] for k in range(1,21)])
    assert np.array_equal(sample,q['sample']) and np.array_equal(q['I'],I[sample])
    assert np.allclose(p[sample],q['pred'],atol=1e-6) and np.array_equal(q['target'],target[sample])
    assert np.array_equal(q['mask'],mask[I[sample]]) and np.array_equal(q['input'],np.where(mask,s,0)[I[sample]])
    assert np.array_equal(q['seen'],np.array(a['seen'])[sample])
    err=(p-target[:,:,None])**2;early=(pos>=2)&(pos<=8)
    M=np.stack([err[b].mean((0,3)) for b in [early&(j>4)&(j<=8),early&(j>8)&(j<=12),early&(j>12),early&(j>4)&((j<=8)|(j>12)),pos==1,np.ones(len(I),bool)]])
    assert np.allclose(M,q['means'],atol=1e-6)
    seen=np.array(a['seen'])
    for group,region in zip(np.array(q['strips']).reshape(2,2,5,7),[pos==1,pos>=9]):
        for row,b in zip(group,[seen,~seen]):
            i,k=np.where(b&region[:,None]);assert np.allclose(row,err[i,:,:,k].mean(0))
    pool=M[3,:3].mean(0)
    for k in [0,1,2,5]:
        tests=[M[l,3,k]/M[l,3,3:5].min()<=.85 for l in [0,2]]+[pool[k]<=.95*min(pool[3:5])]
        if k==5:assert all(tests)==q['known'];continue
        tests.extend(M[5,:3,k]<=1.05*M[5,:3,4]+.005)
        tests.extend([M[1,3,k]<=1.2*M[1,3,4]+.01,*list(np.array(level[k])<=1.2*old+.01)])
        assert tests==q['tests'][k] and all(tests)==q['passed'][k]
    assert np.array_equal(pool[0]<=.95*pool[[1,2,6]],q['extra'])
for key in ['passed','extra','known','level']:print(key,np.mean([q[key] for q in R],0))
M=np.array([q['means'] for q in R])
print('mean',M.mean(0)[[0,2,3,5]].round(4),'pool',M[:,3,:3].mean((0,1)).round(4),M[:,3,:3].mean(1).std(0,ddof=1).round(4))
print('hidden',np.mean([q['strips'] for q in R],0)[[1,3],4].round(4))
print('failed',np.sum(~np.array([q['tests'] for q in R]),0))
