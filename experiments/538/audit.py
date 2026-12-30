from run import *
import itertools
from pm7.integrated.r529.scale import unit
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
pairs=np.array([np.eye(8)[a]*u+np.eye(8)[b]*v for a,b in itertools.combinations(range(8),2) for u,v in itertools.product([-1,1],repeat=2)])
def solve(A,B,C):
    G=np.column_stack([A,np.eye(8)*np.sqrt(.01*(A*A).sum()/8+1e-8)])
    return np.linalg.lstsq(G.T,np.column_stack([C,np.zeros((8,8))]).T,rcond=None)[0].T@B
for k,r in enumerate(rows):
    y,c,E,b,a=world(k);A,B=E[0];C,D=E[1]
    check(y[579:960:4],c[579:960:4]);check(y[::2],c[::2])
    for j in range(288):
        for i in range(1 if 144<=j<240 else 2):
            t=4*j+1+2*i;check((y[t]-c[t]).flatten(),a[j]*E[int(j>=144),i,b[j]])
    w,m=acquire(y,b,a);check(m,np.array(r['inputs']).reshape(3,8,-1))
    alt=y.copy();alt[960:]=1-alt[960:];check(acquire(alt,b,a)[1],m)
    for i,(start,end,h) in enumerate([(0,144,1),(0,144,3),(144,240,1)]):
        for u in range(8):
            ids=np.where(b[start:end]==u)[0]+start
            v=(y[ids*4+h]-y[ids*4])*a[ids,None,None]
            check(m[i,u],v.mean(0).flatten() if len(ids) else 0)
    P=np.array(r['maps']).reshape(7,8,-1);check(P[0],solve(*m));check(P[2],m[1])
    check(P[3],solve(m[0],m[1][np.arange(8)-1],m[2]));check(P[4],solve(A,m[1],C));check(P[5],solve(A,B,C));check(P[6],D)
    for j,x in enumerate(m[2]):
        d=np.array([[np.linalg.norm(x-s*v) for v in m[0]] for s in [1,-1]])
        u,v=np.unravel_index(d.argmin(),d.shape);check(P[1,j],(1-2*u)*m[1,v])
    q=np.concatenate([parent.questions(k,j) for j in (101,102)],1)
    for i,M in enumerate([np.stack([m[2],C]),P]):
        X=q[i].reshape(256,-1).T
        true=pairs@M[-1]@X;loss=np.array(r['loss'] if i else r['short'])
        check(loss[-1],true.max(0)-true.mean(0))
        for j,H in enumerate(M[:-1]):
            scores=pairs@H@X
            act=choose(H.reshape(1,8,28,28),q[i])[0]
            check((act*(H@X).T).sum(1),scores.max(0))
            check(loss[j],true.max(0)-(act*(M[-1]@X).T).sum(1))
    for e in r['samples']:
        l=e['l'];check(e['q'],q[1,l]);check(e['choices'],choose(P.reshape(7,8,28,28),q[1])[:,l]);check(e['scores'],np.array(e['choices'])@D@q[1,l].flatten())
    effect=((np.concatenate([P[:-1],np.zeros_like(D)[None]])-D)**2).mean((1,2))
    check(effect,r['cost'][1])
    for name,i in [('err',2),('loss',0),('short',3)]:check(np.array(r[name]).mean(0 if i==2 else 1),r['cost'][i])
    prior=np.zeros_like(y)
    for j in range(288):
        start=144 if j>=144 else 0
        ids=np.where(b[start:j]==b[j])[0]+start
        if not len(ids):continue
        for h in ([1,3] if j<144 else [1]):
            prior[4*j+h]=a[j]*((y[4*ids+h]-y[4*ids])*a[ids,None,None]).mean(0)
    check(prior[:960],w[:960])
    for n,M in enumerate([P[0],P[2],np.zeros_like(D)]):
        prior[963::4]=a[240:,None,None]*M[b[240:]].reshape(-1,28,28)
        z=(y-prior).clip(0,1)
        inp,fore=vision(y,k,b,a,w,M);check(inp,z)
        idx=[j for j in range(963,1152,4) if j%24!=23]
        check(((fore[idx]-c[np.array(idx)+1])**2).mean((1,2)),np.array(r['err'])[:,n])
        e=r['visual'];t=e['t'];check(e['x'][n],z[t-1:t+1]);check(e['out'][n],fore[t]);check(e['target'],c[t+1]);check(e['cost'][n],r['err'][idx.index(t)][n])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([538,2]).integers(0,12,(50000,12))
for i in range(4):
    x=np.array([r['cost'][i] for r in rows]);check(x.mean(0),s['cost'][i])
    for j,a in enumerate(x.T):
        v=a-x[:,0];check(s['effects'][i][j],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified switch, causal effects, least squares, all 112 options, visual stream and estimates')
