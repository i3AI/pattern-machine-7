from run import *
rows=json.loads((here/'results.json').read_text())
stats=json.loads((here/'estimates.json').read_text())
def eq(x,y):np.testing.assert_allclose(x,y,rtol=1e-7,atol=1e-8)
for r in rows:
    n=r['n'];m=n//2
    (reader,A,c,init,x,y,Q,eps,q),cols,noise=setup(r['seed'],n,r['condition'])
    eq(cols,r['cols']);W=reader.proj[0];V=reader.maps[1]
    age=np.arange(n,len(x));tra=np.array(r['training'])
    def check(t,state,h,p):
        base=state
        for u in h[-7:]:base=base*.9+np.sign(u)*p[abs(u)-1]
        cand=np.r_[age+1,-age-1]
        vals=.9*base+np.vstack([p[age],-p[age]])
        a=np.linalg.norm(vals-q[t],axis=1).argmin()
        return cand[a],vals[a]
    seq=np.r_[Q,tra]
    T=[init]
    def roll(T,seq):
        for u in seq:T.append(.9*T[-1]+np.sign(u)*y[abs(u)-1])
    roll(T,seq[:n])
    for t,u in enumerate(tra):
        z=A/(1.1+c)
        assert check(t,T[t],seq[:t+7],np.c_[z@W,z@V])[0]==u
        b=abs(u)-1
        obs=x[b].copy();obs[cols]*=-1
        A[b]+=obs+np.sign(u)*eps[t];c[b]+=1
    Z=A/(1.1+c);Y=np.zeros_like(y[:,:8]);valid=[]
    for b in age:
        ix=np.flatnonzero(abs(tra[:-7])==b+1)
        if len(ix):
            valid.append(b)
            Y[b]=y[b,:8]+(np.sign(tra[ix,None])*noise[ix]).mean(0)
    assert len(valid)==r['taught']
    F=Z@W;S=Z@V;R=Y[valid]-F[valid];X=Z[valid]
    H=np.linalg.solve(W@W.T+.1*np.eye(32),W).T
    good=Z.copy();bad=Z.copy()
    good[valid]+=R@H;bad[valid]+=(np.roll(Y[valid],1,0)-F[valid])@H
    upper=F+Z@X.T@np.linalg.solve(X@X.T+1.1*np.eye(len(valid)),R)
    direct=F.copy();direct[valid]=Y[valid]
    second=S+(direct-F)@np.linalg.lstsq(W,reader.maps[4],rcond=None)[0]
    outputs=[np.c_[good@W,good@V],np.c_[F,S],np.c_[bad@W,bad@V],np.c_[upper,S],np.c_[direct,S],np.c_[direct,second],y]
    for j,path in enumerate(r['paths']):
        z=[good,Z,bad,Z,Z,Z,Z][j];p=outputs[j]
        h=np.r_[seq,path['actions']];traj=T.copy();roll(traj,h[n:])
        for t in range(n,n+m):
            u,out=check(t,traj[t],h[:t+7],p)
            assert u==h[t+7]
            b=abs(u)-1
            for e in path['samples']:
                if e['t']==t:
                    for key,val in dict(pending=h[t:t+7],state=traj[t],goal=q[t],prior=Z[b],code=z[b],early=x[b],teacher=Y[b],count=(abs(tra[:-7])==b+1).sum(),action=u,pulse=np.sign(u)*p[b],actual=np.sign(u)*y[b],out=out,truth=traj[t+8]).items():eq(e[key],val)
        loss=np.square(np.array(traj[n+8:])-q[n:n+m]).reshape(m,2,8).mean(2)
        eq(loss,path['loss'])
        cost=[((z[age]-x[age])**2).mean(),*np.square(p[age]-y[age]).reshape(m,2,8).mean((0,2)),loss.mean(),*loss.mean(0),loss[m//2:].mean()]
        eq(cost,path['cost']);eq(cost,np.array(r['cost'])[:,j])
    assert r['win']==[r['cost'][3][0]<r['cost'][3][l] for l in [1,4,5]]
draw=np.random.default_rng([571,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,3,4,5,6]):
        d=a-a[:,:,j,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Verified teacher cutoff, alternative inverse, common predictions, all decisions, trajectories and summaries')
