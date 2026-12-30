from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
for name,v in estimate(rows).items():check(v,s[name])
def rebuild(X,Y,times,delay):
    def fit(n,fast):
        A=X[:,:n];B=Y[:,:n]
        w=.9**np.arange(n-1,-1,-1)[:,None] if fast else np.ones((n,1))
        return np.linalg.solve(A.swapaxes(1,2)@(w*A)+(.1+(.9**n if fast else 1))*np.eye(8),A.swapaxes(1,2)@(w*B))
    scores=[]
    for fast in (False,True):
        pred=[];targets=[]
        for block in np.unique(times//64)[1:]:
            ix=np.flatnonzero(times//64==block)
            if fast:
                for i in ix[-8:]:
                    pred.append(X[:,i:i+1]@fit(i-delay+1,True))
                    targets.append(Y[:,i:i+1])
            else:
                pred.append(X[:,ix[:8]]@fit(ix[0],False))
                targets.append(Y[:,ix[:8]])
        y=np.concatenate(targets,1)
        scores.append(1-((np.concatenate(pred,1)-y)**2).sum((1,2))/(y*y).sum((1,2)))
    return fit(len(times),False),np.array(scores)
for r in rows:
    Y,test,m,ports,roles=world(r['seed'],r['d'])
    check(roles,r['roles']);inv=np.argsort(roles)
    check(ports[inv[0]],Y[2])
    for u in (0,1):
        check(ports[inv[u+1],m[u]],Y[2,m[u]])
        check(np.sort(abs(ports[inv[u+1]])),np.sort(abs(Y[2])))
    Z=np.stack([small(pair(z)) for z in ports])
    for i in range(4):
        j=i//2;h=1+2*(i%2);u=1-j
        a=np.where(m[u]&(np.arange(1024)%64>0))[0]
        b=np.where(m[j]&(np.arange(1024)%64>0)&(np.arange(1024)%64<64-h))[0]
        T,x=rebuild(np.tile(small(pair(Y[u]))[a],(4,1,1)),Z[:,a],a,1)
        R,y=rebuild(Z[:,b],np.tile(Y[j,b+h],(4,1,1)),b,h)
        check(T,r['links'][i][0]);check(R,r['links'][i][1])
        z=np.minimum(x,y)
        check([x,y,z],r['scores'][i]);check(z.argmax(1),r['decisions'][i])
        tt=stable.times
        msg=small(pair(test[u]))[tt]@T
        p=msg@R
        Q=np.stack([*p[z.argmax(1)],p.mean(0),p[inv[3]],p[inv[0]],p[0]*0,p[inv[1:3]].mean(0)])
        v=((Q-test[j,tt+h])**2).mean(2).T
        check(v,r['values'][i]);check(v.mean(0),r['cost'][i])
        for e in r['samples'][2*i:2*i+2]:
            t=e['t'];check(e['x'],test[u,t-1:t+1]);check(e['msg'],msg[:,t-64]);check(e['paths'],p[:,t-64]);check(e['out'],Q[:,t-64]);check(e['target'],test[j,t+h])
print('Port identities, independent block and delayed forecasts, compositions and summaries verified')

