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
R=load(475);assert [r['seed'] for r in R]==list(range(43200,43220))
missing=extra=0
for r,v,z,q in zip(*map(load,[463,465,470]),R):
    ch=prev.prefix(r,v,z);s,d,dur=world(q['seed'])
    assert np.array_equal(q['signal'],s) and np.array_equal(q['d'],d) and np.array_equal(q['dur'],dur)
    true=np.r_[0,d.cumsum()[:-1]];g=[0]
    for i in range(1,len(s)):
        if np.sum((s[g[-1]:i].mean(0)-s[i])**2)>.96*(1+1/(i-g[-1])):g.append(i)
    assert g==q['flags']
    missing+=len(set(true)-set(g));extra+=len(set(g)-set(true))
    I=np.arange(0,true[-1],5);I=I[I>=true[53]];assert np.array_equal(I,q['I'])
    p=np.array(q['pred']);banks=[]
    for starts,js in [(np.array(g),[0,1,2]),(np.arange(0,len(s),6),[3]),(true,[4])]:
        models=[prev.prev.prev.Loop(ch,names[j]) if j in [1,2] else prev.EventLoop(prev.EventStore(ch,'Once'),'Once') for j in js]
        last=None
        for n,(a,b) in enumerate(zip(starts,np.r_[starts[1:],len(s)])):
            for k in range(np.searchsorted(I,a),np.searchsorted(I,b)):
                i=I[k];x=s[a:i+1].mean(0)
                probs=renew(np.diff(starts[max(0,n-24):n+1]).tolist(),i-a+1)
                if js[0]==0:assert np.allclose(p[k,:,5],x)
                for j,m in zip(js,models):
                    w=m.unit.w[0];proposals=np.stack([np.zeros_like(w),*[w@t for t in m.maps()]])
                    mat=(51*w+proposals.mean(0))/52
                    out=np.array([x@np.linalg.matrix_power(mat,t) for t in range(12)])
                    assert np.allclose(p[k,:3,j],probs@out,atol=1e-7) and np.allclose(p[k,3,j],out[1])
            if b==len(s):break
            avg=s[a:b].mean(0)
            if last is not None:
                for m in models:
                    m.predict(last);m.observe(last,avg)
            last=avg
        if js[0]!=3:banks.append(models[0].maps())
    assert np.allclose(q['banks'],banks)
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
    for k,i in enumerate(I):
        t=np.searchsorted(true,i,side='right')-1
        target=[i+2,i+6,i+11,true[t+1]]
        assert target==q['future'][k]
        err=np.mean((p[k]-s[target,None])**2,2)
        j=np.searchsorted(np.cumsum(dur),t,side='left');pos=t-sum(dur[:j])
        masks[5].append(err)
        if pos==1:masks[4].append(err)
        if 2<=pos<=8 and j>4:
            l=0 if j<=8 else 1 if j<=12 else 2
            masks[l].append(err)
            if l!=1:masks[3].append(err)
    M=np.array([np.mean(l,0) for l in masks]);assert np.allclose(M,q['means'])
    for l,j in enumerate([0,4]):
        ok=[all(M[k,3,j]<=.8*M[k,3,h] for h in [1,2]) for k in [0,2]]
        ok.append(all(M[3,:3,j].sum()<=.95*M[3,:3,h].sum() for h in [1,2,3,5]))
        ok.extend(M[5,:3,j]<=1.05*M[5,:3,2]+.005)
        ok.append(M[1,3,j]<=1.2*M[1,3,2]+.01)
        ok.extend(np.array(level[l])<=1.2*old+.01)
        assert ok==q['tests'][l] and all(ok)==q[['live','told'][l]]
print('boundaries missed, extra',missing,extra)
for k in ['live','told']:print(k,sum(q[k] for q in R),[q['seed']-43200 for q in R if not q[k]])
M=np.array([q['means'] for q in R])
print(M.mean(0).round(4),M.std(0,ddof=1)[:,:,0].round(4))
T=np.array([q['tests'] for q in R])
for method in T.transpose(1,2,0):print([np.flatnonzero(~t).tolist() for t in method])
print(np.mean([q['level'] for q in R],0),np.mean([q['old'] for q in R],0))
