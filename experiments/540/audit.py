from run import *
from pm7.integrated.r540.discovery import discover
from pm7.integrated.r529.scale import unit,patches
import itertools
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
def fit(A,B,X):
    G=np.column_stack([A,np.eye(len(A))*np.sqrt(.01*(A*A).sum()/len(A)+1e-8)])
    return np.linalg.lstsq(G.T,np.column_stack([X,np.zeros((len(X),len(A)))]).T,rcond=None)[0].T@B
options=np.array([u*np.eye(8)[i]+v*np.eye(8)[j] for i,j in itertools.combinations(range(8),2) for u,v in itertools.product([-1,1],repeat=2)])
rows=json.loads((here/'results.json').read_text())
for r in rows:
    k=r['seed'];y,c,E,b,a,given=world(k,r['d'])
    y0,_,_,u,v=prev.world(k,r['d'])
    check(y[768:],y0[768:]);check(y[::2],c[::2])
    rng=np.random.default_rng([540,k]);ids=rng.permutation(16);order=rng.permutation(192)
    check(given,np.argsort(ids)<8)
    assert np.sum(np.diff(given[b[:192]].astype(int))!=0)>40
    for j,o in enumerate(order):
        assert b[j]==ids[u[o]+8*(o//96)] and a[j]==v[o]
        check(y[4*j:4*j+4]-c[4*j:4*j+4],y0[4*o:4*o+4]-c[4*o:4*o+4])
    X,Y,Q=observe(y[:960],b[:240],a[:240])
    check(np.array(r['pair']).reshape(2,16,-1),[X,Y]);check(np.array(r['query']).reshape(8,-1),Q)
    for m,start,end,h in [(X,0,192,1),(Y,0,192,3),(Q,192,240,1)]:
        for button in range(len(m)):
            j=np.where(b[start:end]==button)[0]+start
            check(m[button],((y[4*j+h]-y[4*j])*a[j,None,None]).mean(0).ravel() if len(j) else 0)
    def assign(L,R):
        def err(A,w):
            p=fit(A,A,w[None])[0]
            return np.sum((p-w)**2)/(w@w+1e-12)
        costs=[]
        for i in range(16):
            sel=np.arange(16)!=i
            costs.append([err(L[sel],R[i]),err(R[sel],L[i])])
        return np.array(costs)
    z=assign(X,Y);check(z,r['dist']);first=z[:,0]<z[:,1]
    check(discover(X[::-1],Y[::-1])[0][::-1],first)
    z=assign(X.reshape(16,28,28)[:,:,np.arange(28)-7].reshape(16,-1),Y)
    rand=np.random.default_rng([540,k,8]).permutation(first)
    flags=[first,rand,z[:,0]<z[:,1]];check(flags,r['roles']);check(given,r['given'])
    check(r['cost'][3],[*(np.mean(f!=given) for f in flags),.5])
    outputs=[];mid=[]
    for f in [first,None,rand,flags[2],given]:
        if f is not None and (f.all() or not f.any()):
            outputs.append(0*Q);mid.append(0*Q);continue
        l=np.ones(16,bool) if f is None else f
        h=np.ones(16,bool) if f is None else ~f
        mid.append(fit(X[l],Y[l],Q));outputs.append(fit(X[h],Y[h],mid[-1]))
    P=np.stack([*outputs,E[2,2]])
    check(np.stack([*mid,E[2,1]]),np.array(r['mid']).reshape(6,8,-1));check(P,np.array(r['maps']).reshape(P.shape));check(r['x'],y[960]);check(r['actual'],c[963])
    check(r['cost'][1],((np.vstack([P[:-1],0*P[:1]])-P[-1])**2).mean((1,2)))
    q=np.concatenate([prev.parent.questions(k,j)[1] for j in (103,104)])
    s=P@q.reshape(256,-1).T
    true=options@s[-1];best=true.max(0)
    check(r['loss'][-1],best-true.mean(0))
    for j,z in enumerate(s):
        act=prev.old.choose(P[j:j+1].reshape(1,8,28,28),q)[0]
        check((act*z.T).sum(1),(options@z).max(0))
        if j<5:check(r['loss'][j],best-(act*s[-1].T).sum(1))
        for e in r['samples']:
            l=e['l'];check(e['goal'],q[l]);check(e['choices'][j],act[l]);check(e['scores'][j],act[l]@s[-1,:,l])
    check(r['cost'][0],np.mean(r['loss'],1))
    for _,_,bank in unit(y[:960],1,1,k,0):pass
    errors=[]
    for t in range(963,len(y),4):
        if t%24==23:continue
        inputs=[];outputs=[]
        for p in [P[0],P[1],0*P[0]]:
            u=(y[t]-a[t//4]*p[b[t//4]].reshape(28,28)).clip(0,1)
            left,right=patches(np.stack([y[t-1],u]))
            error=((left@bank.T-u.reshape(-1,1))**2).reshape(28,28,-1)
            choice=sum(np.roll(error,(i,j),(0,1)) for i in range(-3,4) for j in range(-3,4)).round(11).argmin(2)
            inputs.append(u);outputs.append((right*bank[choice.ravel()]).sum(1).clip(0,1).reshape(28,28))
        errors.append(((np.array(outputs)-c[t+1])**2).mean((1,2)))
        if t==r['visual']['t']:
            for name,v in dict(prev=y[t-1],inputs=inputs,out=outputs,target=c[t+1],cost=errors[-1]).items():check(r['visual'][name],v)
    check(r['err'],errors);check(r['cost'][2],np.mean(errors,0))
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([540,2]).integers(0,12,(50000,12))
for i in range(8):
    x=np.array([r['cost'][i%4] for r in rows[12*(i//4):12*(i//4+1)]]);check(x.mean(0),s['cost'][i])
    for j,v in enumerate(x.T):
        d=v-x[:,0];check(s['effects'][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified interleaving, reconstruction errors, role assignments, fits, 112 choices, visual filters and intervals')

