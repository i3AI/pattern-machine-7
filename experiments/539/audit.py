from run import *
from pm7.integrated.r529.scale import unit,patches
import itertools
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
def fit(A,B,X):
    G=np.column_stack([A,np.eye(len(A))*np.sqrt(.01*(A*A).sum()/len(A)+1e-8)])
    return np.linalg.lstsq(G.T,np.column_stack([X,np.zeros((len(X),len(A)))]).T,rcond=None)[0].T@B
options=np.array([u*np.eye(8)[i]+v*np.eye(8)[j] for i,j in itertools.combinations(range(8),2) for u,v in itertools.product([-1,1],repeat=2)])
rows=json.loads((here/'results.json').read_text())
for r in rows:
    k=r['seed'];y,c,E,b,a=world(k,r['d'])
    check(y[::2],c[::2]);check(y[771:960:4],c[771:960:4])
    for j in range(288):
        for h,i in enumerate((0,1) if j<96 else (1,2) if j<192 else (0,) if j<240 else (0,2)):
            t=4*j+1+2*h
            check(y[t]-c[t],a[j]*E[min(j//96,2),i,b[j]].reshape(28,28))
    m=np.array(r['inputs']).reshape(5,8,-1)
    check(m,collect(y[:960],b[:240],a[:240]))
    for i,(start,end,h) in enumerate([(0,96,1),(0,96,3),(96,192,1),(96,192,3),(192,240,1)]):
        for button in range(8):
            j=np.where(b[start:end]==button)[0]+start
            check(m[i,button],((y[4*j+h]-y[4*j])*a[j,None,None]).mean(0).ravel() if len(j) else 0)
    A,B,C,D,X=m;U=np.vstack([A,C]);V=np.vstack([B,D])
    f=fit(A,B,X);g=fit(U,V,X)
    M=np.stack([f,g,E[2,1]]);check(M,np.array(r['mid']).reshape(M.shape))
    P=np.stack([fit(C,D,f),fit(C,D,X),fit(U,V,g),fit(C[np.arange(8)-1],D,f),fit(E[1,1],E[1,2],fit(E[0,0],E[0,1],E[2,0])),E[2,2]])
    check(P,np.array(r['maps']).reshape(P.shape));check(r['x'],y[960]);check(r['actual'],c[963])
    for i,W in [(1,P),(3,M)]:
        check(r['cost'][i],((np.vstack([W[:-1],0*W[:1]])-W[-1])**2).mean((1,2)))
    q=np.concatenate([parent.questions(k,j)[1] for j in (103,104)])
    s=P@q.reshape(256,-1).T
    true=options@s[-1];best=true.max(0)
    check(r['loss'][-1],best-true.mean(0))
    for j,z in enumerate(s):
        act=old.choose(P[j:j+1].reshape(1,8,28,28),q)[0]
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
        for p in [P[0],P[2],0*P[0]]:
            u=(y[t]-a[t//4]*p[b[t//4]].reshape(28,28)).clip(0,1)
            left,right=patches(np.stack([y[t-1],u]))
            error=((left@bank.T-u.reshape(-1,1))**2).reshape(28,28,-1)
            choice=sum(np.roll(error,(i,j),(0,1)) for i in range(-3,4) for j in range(-3,4)).round(11).argmin(2)
            inputs.append(u);outputs.append((right*bank[choice.ravel()]).sum(1).clip(0,1).reshape(28,28))
        errors.append(((np.array(outputs)-c[t+1])**2).mean((1,2)))
        if t==r['visual']['t']:
            for name,v in dict(prev=y[t-1],inputs=inputs,out=outputs,target=c[t+1],cost=errors[-1]).items():check(r['visual'][name],v)
    check(r['err'],errors);check(r['cost'][2],np.mean(errors,0))
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([539,2]).integers(0,12,(50000,12))
for i in range(8):
    x=np.array([r['cost'][i%4] for r in rows[12*(i//4):12*(i//4+1)]]);check(x.mean(0),s['cost'][i])
    for j,v in enumerate(x.T):
        d=v-x[:,0];check(s['effects'][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified disjoint exposure, fits, 112 choices, visual filters and intervals')
