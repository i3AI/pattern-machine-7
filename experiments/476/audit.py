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
R=load(476);assert [r['seed'] for r in R]==list(range(43200,43220))
missing=extra=0
for r,v,z,orig,q in zip(*map(load,[463,465,470,475]),R):
    ch=prev.prev.prefix(r,v,z);s,mask,y,d,dur=world(q['seed'])
    assert np.array_equal(s,orig['signal']) and np.array_equal(mask,q['mask']) and np.all(mask.sum(1)==6)
    obs=np.where(mask,s,0);assert np.array_equal(obs,q['input'])
    true=np.r_[0,d.cumsum()[:-1]];g=[0]
    def mean(a,b):
        k=mask[a:b].sum(0)
        return obs[a:b].sum(0)/np.maximum(k,1),k
    for i in range(1,len(s)):
        x,k=mean(g[-1],i)
        if np.sum(mask[i]*k*(x-s[i])**2/(1+k))>.96:g.append(i)
    assert g==q['flags']
    missing+=len(set(true)-set(g));extra+=len(set(g)-set(true))
    I=np.arange(0,true[-1],5);I=I[I>=true[53]];assert np.array_equal(I,q['I'])
    p=np.array(q['pred']);assert np.allclose(p[:,:4,5],np.array(orig['pred'])[:,:,0])
    if q['seed']==43200:
        changed=s.copy();changed[~mask]=1e5;ycopy=y.copy();y[:]=-2e6
        test=learn(ch,np.where(mask,changed,np.nan),I)[0]
        assert np.array_equal(test,p[:,:,:5])
        y=ycopy
    models=[prev.prev.prev.prev.Loop(ch,names[j]) if j>=3 else prev.prev.EventLoop(prev.prev.EventStore(ch,'Once'),'Once') for j in [0,2,3,4]]
    last=None;starts=np.array(g)
    for n,(a,b) in enumerate(zip(starts,np.r_[starts[1:],len(s)])):
        mats=[]
        for m in models:
            w=m.unit.w[0];proposals=np.stack([np.zeros_like(w),*[w@t for t in m.maps()]])
            mats.append((51*w+proposals.mean(0))/52)
        prior=np.zeros((4,8)) if last is None else np.array([l@m for l,m in zip(last,mats)])
        for k in range(np.searchsorted(I,a),np.searchsorted(I,b)):
            i=I[k];x,ct=mean(a,i+1)
            assert np.array_equal(ct>0,q['seen'][k])
            prob=renew(np.diff(starts[max(0,n-24):n+1]).tolist(),i-a+1)
            for j,h in enumerate([0,1,1,2,3]):
                state=x if j==2 else np.where(ct,x,prior[h])
                out=np.array([state@np.linalg.matrix_power(mats[h],t) for t in range(12)])
                assert np.allclose(p[k,:,j],np.vstack([prob@out,out[1],state]),atol=1e-7)
            fullstart=orig['flags'][np.searchsorted(orig['flags'],i,side='right')-1]
            assert np.allclose(p[k,4,5],s[fullstart:i+1].mean(0))
        if b==len(s):break
        x,ct=mean(a,b);avg=np.where(ct,x,prior);avg[1]=x
        if last is not None:
            for m,l,h in zip(models,last,avg):
                m.predict(l);m.observe(l,h)
        last=avg
    banks=[m.maps() for m in models[:2]]
    assert np.allclose(q['banks'],banks)
    world_target=y
    level=[]
    for w in banks:
        bank=np.stack([np.zeros((8,8)),*w]);levels=[]
        for h in z['probes']:
            u=np.array(h['u']);y=np.array(h['v']);errs=[]
            for t in range(3,9):
                scores=((u[:,None,t-3:t-1]@bank-u[:,None,t-2:t])**2).sum((2,3))
                idx=scores.argmin(1)
                errs.append(((np.einsum('ni,nij->nj',u[:,t-1],bank[idx])-y[:,t])**2).mean())
            levels.append(np.mean(errs))
        level.append(levels)
    old=np.array(z['level'])[:,2]
    assert np.allclose(old,q['old']) and np.allclose(level,q['level'])
    masks=[[],[],[],[],[],[]]
    strips=[[] for _ in range(4)]
    for k,i in enumerate(I):
        t=np.searchsorted(true,i,side='right')-1
        target=[i+2,i+6,i+11,true[t+1],i]
        assert np.array_equal(q['target'][k],world_target[target])
        raw=(p[k]-world_target[target,None])**2;err=raw.mean(2)
        j=np.searchsorted(np.cumsum(dur),t,side='left');pos=t-sum(dur[:j])
        masks[5].append(err)
        if pos==1:masks[4].append(err)
        if pos==1 or pos>=9:
            for h,seen in enumerate(q['seen'][k]):strips[2*(pos>=9)+int(not seen)].append(raw[:,:,h])
        if 2<=pos<=8 and j>4:
            l=0 if j<=8 else 1 if j<=12 else 2
            masks[l].append(err)
            if l!=1:masks[3].append(err)
    for group,(n,m) in zip(strips,q['strips']):
        assert len(group)==n and np.allclose(np.mean(group,0),m)
    M=np.array([np.mean(l,0) for l in masks]);assert np.allclose(M,q['means'])
    for j in range(3):
        ok=[all(M[k,3,j]<=.85*M[k,3,h] for h in [3,4]) for k in [0,2]]
        ok.append(all(M[3,:3,j].sum()<=.95*M[3,:3,h].sum() for h in [3,4]))
        ok.extend(M[5,:3,j]<=1.05*M[5,:3,4]+.005)
        ok.append(M[1,3,j]<=1.2*M[1,3,4]+.01)
        ok.extend(np.array(level[min(j,1)])<=1.2*old+.01)
        assert ok==q['tests'][j] and all(ok)==q['passed'][j]
    pooled=M[3,:3].sum(0)
    assert (pooled[0]<=.9*min(pooled[1:3]))==q['extra'] and (pooled[1]<=.9*pooled[2])==q['output']
print('missed extra',missing,extra)
for k in ['passed','extra','output','level']:print(k,np.mean([q[k] for q in R],0))
M=np.array([q['means'] for q in R])
print(M.mean(0).round(4),M[:,3,:3].mean(1).std(0,ddof=1).round(4))
T=np.array([q['tests'] for q in R])
for method in T.transpose(1,2,0):print([np.flatnonzero(~t).tolist() for t in method])
print(np.mean([[s[1] for s in q['strips']] for q in R],0)[:,[3,4]].round(4))
