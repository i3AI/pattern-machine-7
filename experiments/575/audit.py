from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
refs=json.loads((here.parent/'574/results.json').read_text())
def eq(x,y):np.testing.assert_allclose(x,y,atol=2e-7,rtol=1e-6)
def ridge(X,Y):return np.linalg.solve(X.T@X+1.1*np.eye(X.shape[1]),X.T@Y)
for r,ref in zip(rows,refs):
    n=r['n'];k=r['seed'];L=18*n
    x,y,eps,_=old.setup(k,n,r['family'])
    ids=ref['paths'][0]['actions'][:L]
    p,s,_=old.menus(n)
    A=np.zeros((L,2*n));A[np.arange(L)[:,None],p[ids]]=s[ids]/np.sqrt(2)
    early=A@x+eps[:L,:32];late=A@y+eps[:L,32:]
    G=1.1*np.eye(2*n);H=np.zeros_like(x);Z=[]
    for t,a in enumerate(A):
        G+=np.outer(a,a);H+=np.outer(a,early[t])
        if t>=7:Z.append(A[t-7]@np.linalg.solve(G,H))
    def both(X):return np.hstack([ridge(X,late[:-7,:8]),ridge(X[:12*n],late[:12*n,8:])])
    M=np.linalg.solve(G,H)@both(np.array(Z));D=both(A[:-7])
    broken=M.copy();broken[:,8:]=M[np.r_[1:n,0,n+1:2*n,n],8:]
    maps,w,queue=setup(ref)
    assert r['family']==ref['family'] and k==ref['seed'] and n==ref['n']
    eq(maps,[M,D,broken,y,M,M,np.zeros_like(M)]);eq(queue,A[-7:])
    rng=np.random.default_rng([575,k,n])
    q=rng.normal(size=(4*n//12,2,8))
    q=np.repeat(4*q/np.linalg.norm(q,axis=-1,keepdims=True),12,0).reshape(-1,16)
    bank=rng.normal(size=(4*n,256,2*n));bank/=np.linalg.norm(bank,axis=2,keepdims=True)
    for h,path in enumerate(r['paths']):
        u=np.array(path['actions']);hist=np.vstack([A,u])
        powers=np.sum(u*u,1);assert powers.max()<=1+1e-9
        levels=hist@y
        for l in range(1,len(hist)):levels[l]+=.9*levels[l-1]
        eq(w,levels[L-8]);P=maps[h]
        base=np.array(levels[L-8:-8])
        for t in range(7,0,-1):base=.9*base+hist[L-t:-t]@P
        base*=.9;rvec=q-base
        if h<4:
            proposed=np.linalg.solve(P@P.T+.1*np.eye(2*n),P@rvec.T).T
            eq(u,proposed/np.maximum(1,np.linalg.norm(proposed,axis=1,keepdims=True)))
        elif h==6:eq(u,0)
        else:
            for t,goal in enumerate(rvec):
                options=(P@goal)[None] if h==4 else bank[t]
                options=options/np.linalg.norm(options,axis=1,keepdims=True)
                out=options@P
                steps=np.clip(np.einsum('ij,j->i',out,goal)/(.1+np.sum(out*out,1)),-1,1)
                score=np.sum(np.square(out*steps[:,None]-goal),axis=1)+.1*steps**2
                j=score.argmin();eq(u[t],options[j]*steps[j])
        pred=base+u@P;truth=levels[L:]
        for e in path['samples']:
            t=e['t']
            for key,val in dict(pending=hist[L+t-7:L+t],action=u[t],goal=q[t],state=levels[L+t-8],pulse=u[t]@P,actual=u[t]@y,out=pred[t],truth=truth[t]).items():eq(e[key],val)
        loss=np.square(truth-q).reshape(-1,2,8).mean(2);eq(loss,path['loss'])
        size=powers**2/np.maximum((u**4).sum(1),1e-30)
        cost=[loss.mean(),*loss.mean(0),loss[len(loss)//2:].mean(),powers.mean(),size.mean(),np.square(u@P-u@y).mean(),np.square(pred-truth).mean()]
        eq(cost,path['cost']);eq(cost,np.array(r['cost'])[:,h])
    assert r['win']==[r['cost'][0][0]<r['cost'][0][l] for l in (1,4,5)]
draw=np.random.default_rng([575,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),o['cost'])
    for h in range(6):
        d=a-a[:,:,h,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('History, matched refits, continuous actions, effort, outcomes, examples and summaries verified')
