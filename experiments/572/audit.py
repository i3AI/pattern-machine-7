from run import *
rows=json.loads((here/'results.json').read_text())
stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8)
for r in rows:
    n=r['n'];x,y,eps,q,random=setup(r['seed'],n,r['family'])
    for h,path in enumerate(r['paths']):
        actions=np.array(path['actions']);i=abs(actions)-1;s=np.sign(actions)
        T=len(i);true=s[:,None]*y[i]
        for t in range(1,T):true[t]+=.9*true[t-1]
        states=np.vstack([np.zeros((8,16)),true])
        err=np.square(true-q).reshape(-1,2,8).mean(2)
        spans=[(0,1),(10,12),(12,18),(16,18),(18,20),(0,20)]
        score=[err[l*n:b*n].mean() for l,b in spans]+[err[12*n:18*n,1].mean()]
        eq(path['coverage'],[len(set(abs(actions[l*n:b*n]))-{0})/d for l,b,d in [(0,12,n),(12,18,2*n),(18,20,n)]])
        early=np.zeros((T,32))
        for b in np.unique(i):
            ix=np.flatnonzero(i==b)
            early[ix[1:]]=(x[b]+eps[ix[:-1],:32]*s[ix[:-1],None]).cumsum(0)/(np.arange(1,len(ix))[:,None]+1.1)
        signed=y[i]+s[:,None]*eps[:,32:]
        X=np.zeros_like(x);D=np.zeros_like(y);counts=np.full((len(x),2),1.1)
        G=np.tile(1.1*np.eye(32),(2,1,1));H=np.zeros((2,32,8))
        menu=[np.arange(n),np.arange(n,3*n)]
        tests=[]
        for t in range(T):
            if h in (0,2):
                if t%8==0:
                    b=np.arange(max(0,t-15),max(0,t-7))
                    for l in [0,1]:
                        u=b if not l else b[i[b]<n]
                        G[l]+=early[u].T@early[u];H[l]+=early[u].T@signed[u,l*8:l*8+8]
                    W=np.hstack(np.linalg.solve(G,H))
                p=X@W
            elif h==1:
                if t>=8:
                    b=i[t-8];width=16 if b<n else 8
                    D[b,:width]+=signed[t-8,:width];counts[b,:width//8]+=1
                p=(D.reshape(-1,2,8)/counts[:,:,None]).reshape(-1,16)
            else:p=y if h==3 else y*0
            if t in [12*n,12*n+8,18*n]:tests.append([np.square(p[b]-y[b]).reshape(-1,2,8).mean((0,2)) for b in menu])
            b=menu[int(12*n<=t<18*n)]
            recent=np.arange(max(0,t-7),t)
            base=.9**8*states[t]+(.9**(t-recent)*s[recent])@p[i[recent]]
            if h==2 and t<12*n:assert actions[t]==random[t]
            elif h==4:assert actions[t]==0
            else:
                trial=np.vstack([p[b],-p[b]])+base-q[t]
                pick=np.linalg.norm(trial,axis=1).argmin()
                assert np.r_[b+1,-b-1][pick]==actions[t],(r['seed'],n,t,h)
            for e in path['samples']:
                if t==e['t']:
                    for key,val in dict(early=s[t]*early[t] if h in (0,2) else [],earlyTarget=s[t]*x[i[t]],state=states[t],goal=q[t],out=base+s[t]*p[i[t]],truth=true[t],action=actions[t],pending=np.r_[np.zeros(7-len(recent)),actions[recent]],pulse=s[t]*p[i[t]],actual=s[t]*y[i[t]]).items():eq(e[key],val)
            if h in (0,2):
                b=i[t];X[b]=(X[b]*counts[b,0]+x[b]+s[t]*eps[t,:32])/(counts[b,0]+1);counts[b,0]+=1
        eq(tests,path['probes'])
        score.extend([tests[2][1][1],*np.array(tests)[:,0].ravel()])
        eq(score,path['cost']);eq(score,np.array(r['cost'])[:,h])
    assert r['win']==[r['cost'][2][0]<r['cost'][2][l] for l in (1,2,4)]
draw=np.random.default_rng([572,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,2,3]):
        d=a-a[:,:,j,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('All decisions, calibration masks, retention checks, examples and costs verified')
