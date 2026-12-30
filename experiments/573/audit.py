from run import *
rows=json.loads((here/'results.json').read_text())
stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
def check(n,data,path,h,common=False):
    x,y,eps,q,_=data
    actions=np.array(path['actions']);i=abs(actions)-1;s=np.sign(actions)
    T=len(i);true=s[:,None]*y[i]
    for t in range(1,T):true[t]+=.9*true[t-1]
    states=np.vstack([np.zeros((8,16)),true])
    err=np.square(true-q).reshape(-1,2,8).mean(2)
    spans=[(0,1),(10,12),(12,18),(16,18),(18,20),(0,20)]
    score=[err[l*n:b*n].mean() for l,b in spans]+[err[12*n:18*n,1].mean()]
    eq(path['coverage'],[len(set(abs(actions[l*n:b*n]))-{0})/d for l,b,d in [(0,12,n),(12,18,2*n),(18,20,n)]])
    before=np.zeros((T,32));arrival=before.copy();after=before.copy()
    for b in np.unique(i):
        ix=np.flatnonzero(i==b)
        v=(x[b]+eps[ix,:32]*s[ix,None]).cumsum(0)/(np.arange(1,len(ix)+1)[:,None]+1.1)
        after[ix]=v;before[ix[1:]]=v[:-1]
        arrival[ix]=v[np.searchsorted(ix,ix+8)-1]
    signed=y[i]+s[:,None]*eps[:,32:]
    X=np.zeros_like(x);menu=[np.arange(n),np.arange(n,3*n)]
    last=np.full((2,len(x)),-10*T,int)
    sums=np.zeros((2,len(x),32));counts=np.zeros((2,len(x)))
    goals=np.zeros((2,len(x),8))
    G=np.tile(1.1*np.eye(32),(2,1,1));H=np.zeros((2,32,8))
    tests=[]
    for t in range(T):
        if t%8==0:
            b=np.arange(max(0,t-15),max(0,t-7))
            for l in (0,1):
                u=b if l==0 else b[i[b]<n]
                Y=signed[u,l*8:l*8+8]
                if h in (1,2):
                    a=(before if h==1 else arrival)[u]
                    G[l]+=a.T@a;H[l]+=a.T@Y
                else:
                    np.add.at(counts[l],i[u],1)
                    np.maximum.at(last[l],i[u],u+8)
                    np.add.at(goals[l],i[u],Y)
                    if h==3:np.add.at(sums[l],i[u],arrival[u])
                    a=np.where((counts[l]>0)&(last[l]>t-2*n if h==4 else True))[0]
                    z=sums[l,a]/counts[l,a,None] if h==3 else X[a]
                    G[l]=1.1*np.eye(32)+(z.T*counts[l,a])@z
                    H[l]=z.T@goals[l,a]
            W=np.hstack(np.linalg.solve(G,H))
        if not common or t in (12*n,12*n+8,18*n):p=X@W
        if t in [12*n,12*n+8,18*n]:tests.append([np.square(p[b]-y[b]).reshape(-1,2,8).mean((0,2)) for b in menu])
        if common and t==18*n:return np.array(tests)
        if not common:
            b=menu[int(12*n<=t<18*n)]
            recent=np.arange(max(0,t-7),t)
            base=.9**8*states[t]+(.9**(t-recent)*s[recent])@p[i[recent]]
            trial=np.vstack([p[b],-p[b]])+base-q[t]
            pick=np.linalg.norm(trial,axis=1).argmin()
            assert np.r_[b+1,-b-1][pick]==actions[t],(n,t,h)
            for e in path['samples']:
                if t==e['t']:
                    for key,val in dict(early=s[t]*before[t],earlyTarget=s[t]*x[i[t]],state=states[t],goal=q[t],out=base+s[t]*p[i[t]],truth=true[t],action=actions[t],pending=np.r_[np.zeros(7-len(recent)),actions[recent]],pulse=s[t]*p[i[t]],actual=s[t]*y[i[t]]).items():eq(e[key],val)
        X[i[t]]=after[t]
    eq(tests,path['probes'])
    score.extend([tests[2][1][1],*np.array(tests)[:,0].ravel()])
    eq(score,path['cost'])
    return score
for r in rows:
    n=r['n'];data=setup(r['seed'],n,r['family'])
    for h,p in enumerate(r['paths']):
        c=check(n,data,p,h)
        C=check(n,data,r['paths'][1],h,True)
        eq(r['common'][h],C)
        eq(c+[C[2,0].mean(),*C[2,0],C[2,1,1]],np.array(r['cost'])[:,h])
    assert r['win']==[r['cost'][h][0]<r['cost'][h][1] for h in [14,2,4]]
draw=np.random.default_rng([573,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,2,3]):
        d=a-a[:,:,j,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Verified five refits, common and active trajectories, probes, examples and summaries')
