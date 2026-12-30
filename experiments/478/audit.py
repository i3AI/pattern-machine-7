from run import *
R=load(478);assert [q['seed'] for q in R]==list(range(43200,43220))
def check_fit(A,Y,states,choice):
    # Solve separately by output, only from past observations.
    for k in range(8):
        u=np.eye(16);v=np.zeros(16)
        for i,(x,y) in enumerate(zip(A,Y[:,k])):
            if np.isfinite(y):
                u+=np.outer(x,x);v+=x*y
            else:assert abs(x@np.linalg.solve(u,v)-states[i,choice,k])<1e-7

for r,v,z,q in zip(*map(load,[463,465,470]),R):
    ch=prev.prev.prev.prev.prefix(r,v,z)
    y,x,u,exact,t,d,dur,cut=world(q['seed'])
    ref,mask,target,d0,dur0=prev.prev.world(q['seed'])
    assert np.array_equal(d,d0) and np.array_equal(dur,dur0)
    motion=np.r_[1024:1024+cut,2048+cut:len(t)]
    assert np.array_equal(t[motion],target) and np.array_equal(y[motion],np.where(mask,ref,np.nan),equal_nan=True)
    assert np.all(np.isfinite(y).sum(1)==6)
    ix=np.repeat(np.arange(len(d)),d)
    valid=[i for i in range(0,len(ix),5) if 53<=ix[i]<len(d)-1 and not i<cut<=i+11]
    jm=motion[valid];code=np.r_[0:1013,1024+cut:2037+cut]
    future=np.array([[i+2,i+6,i+11,motion[d.cumsum()[ix[h]]]] for h,i in zip(valid,jm)])
    assert np.array_equal(jm,schedule(d,dur,cut)[0]) and np.array_equal(future,schedule(d,dur,cut)[1])
    states,avg,flags,p,banks=predict(ch,y,x,u,exact,jm,code)
    obs=np.isfinite(y)
    assert np.array_equal(states.transpose(0,2,1)[obs],np.repeat(y[obs,None],4,axis=1))
    assert np.allclose(avg[1:],np.nancumsum(y,axis=0)[:-1]/np.maximum(1,obs.cumsum(0)[:-1]))
    assert np.allclose(states[:,1],np.where(obs,y,avg)) and np.allclose(states[:,3],np.where(obs,y,exact))
    check_fit(x,y,states,0);check_fit(u,y,states,2)
    for k,g in enumerate(q['flags']):
        assert np.array_equal(g,np.flatnonzero(flags[:,k]))
        start=0
        for i in range(1,len(y)):
            delta=states[start:i,k].mean(0)-states[i,k]
            if delta@delta>.96*(1+1/(i-start)):start=i
            assert flags[i,k]==(start==i)
    if q['seed']==43200:
        h=int(jm[len(jm)//2])
        altered=np.where(obs,y,1e8)
        observed=np.where(obs,altered,np.nan);observed[h+1:]=0
        e=exact.copy();e[:]=0
        st,_,_,P,_=predict(ch,observed[:h+11],x[:h+11],u[:h+11],e[:h+11],jm,code)
        assert np.array_equal(states[:h+1,:3],st[:h+1,:3])
        for i in P:
            if i<=h:assert np.array_equal(P[i][[0,1,2]][:,[0,1,2,3,4,6,7]],p[i][[0,1,2]][:,[0,1,2,3,4,6,7]])
    assert np.array_equal(q['banks'],banks)
    for a in q['examples']:
        i=a['i'];h=[i+2,i+6,i+11,i+6] if a['code'] else future[np.searchsorted(jm,i)]
        for key,b in [('x',x[i]),('u',u[i]),('mask',obs[i]),('input',np.nan_to_num(y[i])),('state',states[i]),('actual',t[i]),('pred',p[i]),('target',t[h])]:
            assert np.array_equal(a[key],b)
    # Check direct predictor by masked batch regression at every stored example.
    X=np.lib.stride_tricks.sliding_window_view(states[:,0],8,axis=0).transpose(0,2,1).reshape(-1,64)
    for h in [2,6,11]:
        U=np.tile(np.eye(64),(8,1,1));V=np.zeros((8,64));n=0
        for i in sorted(a['i'] for a in q['examples'] if a['i']>=7+h):
            end=i-6-h;B=X[n:end];C=y[n+7+h:i+1]
            for k,c in enumerate(C.T):
                use=np.isfinite(c);U[k]+=B[use].T@B[use];V[k]+=B[use].T@c[use]
            w=np.linalg.solve(U,V[...,None])[...,0]
            assert np.allclose(w@X[i-7],p[i][[2,6,11].index(h),6],atol=1e-7)
            n=end
    level=[]
    for w in banks:
        bank=np.stack([np.zeros((8,8)),*w]);levels=[]
        for h in z['probes']:
            u=np.array(h['u']);targets=np.array(h['v']);errs=[]
            for offset in range(3,9):
                scores=((u[:,None,offset-3:offset-1]@bank-u[:,None,offset-2:offset])**2).sum((2,3))
                idx=scores.argmin(1)
                errs.append(((np.einsum('ni,nij->nj',u[:,offset-1],bank[idx])-targets[:,offset])**2).mean())
            levels.append(np.mean(errs))
        level.append(levels)
    old=np.array(z['level'])[:,2]
    assert np.allclose(old,q['old']) and np.allclose(level,q['level'])
    windows=[np.arange(1024),np.arange(cut+1024,cut+2048),motion[:64],motion[cut:cut+64],motion]
    rec=np.array([[np.mean(((states[g,j]-t[g])[~obs[g]])**2) for j in range(4)] for g in windows])
    assert np.allclose(rec,q['rec'])
    ce=[]
    for ids in np.split(code,2):
        ce.append([np.mean([(p[i][j]-t[i+h])**2 for i in ids],(0,2)) for j,h in enumerate([2,6,11])])
    assert np.allclose(ce,q['code'])
    windows=[[] for _ in range(6)]
    for h,i,g in zip(valid,jm,future):
        e=((p[i]-t[g,None])**2).mean(2)
        j=np.searchsorted(dur.cumsum(),ix[h]);pos=ix[h]-np.sum(dur[:j])
        windows[5].append(e)
        if pos==1:windows[4].append(e)
        if 2<=pos<=8 and j>4:
            k=0 if j<=8 else 1 if j<=12 else 2
            windows[k].append(e)
            if k!=1:windows[3].append(e)
    M=np.array([np.mean(g,0) for g in windows]);assert np.allclose(M,q['means'])
    pool=M[3,:3].mean(0);assert (pool[0]<=.9*pool[6])==q['flat']
    for l,k in enumerate([0,5]):
        tests=[r[3*l]<=.5*min(r[1:3]) for r in rec]
        tests.extend([M[j,3,k]<=.85*min(M[j,3,1:3]) for j in [0,2]])
        tests.append(pool[k]<=.95*min(pool[1:3]))
        tests.extend(M[5,:3,k]<=1.05*M[5,:3,1]+.005)
        tests.append(M[1,3,k]<=1.2*M[1,3,1]+.01)
        tests.extend(np.array(level[l])<=1.2*old+.01)
        assert tests==q['checks'][l] and all(tests)==q['passed'][l]
print('rec',np.mean([q['rec'] for q in R],0).round(4))
M=np.array([q['means'] for q in R])
print('motion',M.mean(0)[[0,2,3,5]].round(4),'pool',M[:,3,:3].mean((0,1)).round(4),M[:,3,:3].mean(1).std(0,ddof=1).round(4))
for k in ['passed','flat','code','level']:print(k,np.mean([q[k] for q in R],0).round(4))
for tests in np.array([q['checks'] for q in R]).transpose(1,2,0):print([np.flatnonzero(~t).tolist() for t in tests])
