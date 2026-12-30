from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
for key,v in estimate(rows).items():
    if key=='other':
        for x,y in zip(v,s[key]):
            for p,q in zip(x,y):check(p,q)
    else:
        for p,q in zip(v,s[key]):check(p,q)
def rebuild(X,Y):
    n=len(X);G=np.stack([np.eye(8)]*2);H=np.zeros((2,8,Y.shape[1]))
    errors=np.full(2,.01)
    for x,y in zip(X,Y):
        b=np.linalg.solve(G+.1*np.eye(8),H)
        errors=.9*errors+.1*np.mean((x@b-y)**2,1)
        G[0]*=.9;H[0]*=.9
        G+=np.outer(x,x);H+=np.outer(x,y)
    fast,slow=np.linalg.solve(G+.1*np.eye(8),H)
    check(slow,np.linalg.solve(X.T@X+1.1*np.eye(8),X.T@Y))
    w=(errors[1]+1e-8)/(errors.sum()+2e-8)
    return np.stack([w*fast+(1-w)*slow,fast,slow,(fast+slow)/2]),w
for r in rows:
    k,d=r['seed'],r['d']
    Y,test,m=stable.world(k,d)
    z=small(pair(Y[2]));tt=stable.times
    for l in range(4):
        j=l//2;u=1-j;h=1+2*(l%2)
        a=np.where(m[u]&(np.arange(1024)%64>0))[0]
        b=np.where(m[j]&(np.arange(1024)%64>0)&(np.arange(1024)%64<64-h))[0]
        assert not np.intersect1d(a,b).size
        x=small(pair(Y[u]))
        T,f=rebuild(x[a],z[a]);R,g=rebuild(z[b],Y[j,b+h]);D,q=rebuild(x[b],Y[j,b+h])
        check([f,g,q],r['wt'][l])
        src=small(pair(test[u]))[tt]
        msg=src@T
        p=np.concatenate([msg@R,np.zeros((1,256,16)),msg[:,:,[2,3,0,1,6,7,4,5]]@R,src@D])
        val=((p-test[j,tt+h])**2).mean(2).T
        check(val,r['stable'][l]);check(val.mean(0),r['cost'][l])
        for e in r['samples'][l]:
            i=e['t']-64
            check(e['msg'],msg[:,i]);check(e['out'],p[:,i]);check(e['target'],test[j,tt[i]+h])
    y,c,starts=changing.prev.world(k,d)
    for flip in (0,1):
        M=changing.schedule(k,y,starts,flip)
        for j in (0,1):
            z=y[:,1-j].reshape(-1,4,4).mean(2)
            X=np.column_stack([z[:-1],z[1:]])
            valid=np.where(M[:-2,1-j]&M[1:-1,1-j]&M[2:,j])[0]+1
            for e in r['ex'][j::2]:
                if e['flip']!=flip:continue
                t=e['t'];ix=valid[valid<t]
                assert not M[t+1,j]
                models,w=rebuild(X[ix-1],y[ix+1,j])
                check(e['w'],w);check(e['out'][:4],X[t-1]@models);check(e['target'],y[t+1,j])
    v=[np.array(a) for a in r['changing']]
    for i,g in enumerate(v+[np.vstack(v[j:8:2]) for j in (0,1)]):
        check(g[:,3:].mean(0),r['cost'][i+4]);check(g[:,2].mean(),r['weights'][i])
print('Rebuilt stable links, independent temporal weights and masked histories for examples, verified all summaries')

