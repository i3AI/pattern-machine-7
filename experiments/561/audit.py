from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
for k,v in estimate(rows).items():check(v,s[k])
def update(G,H,X,Y):
    n=len(X);w=.9**np.arange(n-1,-1,-1)[:,None]
    return np.stack([.9**n*G[0]+X.T@(w*X),G[1]+X.T@X]),np.stack([.9**n*H[0]+X.T@(w*Y),H[1]+X.T@Y])
def solve(G,H):return np.linalg.solve(G+.1*np.eye(8),H)
def inputs(y):
    a=y[:,:16].reshape(len(y),4,4).mean(2)
    return np.column_stack([a[:-1],a[1:]])
def summary(E):
    a,b=(E**2).reshape(2,8,4,16).mean((1,3))
    return (a-b)/(a+b+1e-8)
for row in rows:
    roles,data=world(row['seed'],row['d'])
    check(roles,row['roles'])
    low=[(np.stack([np.eye(8)]*2),np.zeros((2,8,64))) for _ in range(2)]
    past=np.zeros((2,4));A=np.eye(3);b=np.zeros(3)
    for t,((seen,fresh),(f,w,probes,beta)) in enumerate(zip(data,lifetime(masked(data,999)))):
        check(f,row['features'][t]);check(w,row['weights'][t])
        coef=np.linalg.solve(A+.1*np.eye(3),b);check(coef,beta.flatten());check(coef,row['coeff'][t])
        M=np.zeros((3,3));N=np.zeros(3)
        for i,h in enumerate((1,3)):
            X=inputs(seen)[:-h];Y=seen[1+h:,16:]
            err=[]
            for n in range(len(X)-8,len(X)):
                stop=n-h+1
                err.append(X[n]@solve(*update(*low[i],X[:stop],Y[:stop]))-Y[n])
            recent=summary(np.stack(err,1))
            phi=np.column_stack([np.ones(4),recent,past[i]])
            check(f[i],phi)
            weight=(.5+phi@coef).clip(0,1)
            check(w[i],np.column_stack([weight,np.ones(4),np.zeros(4),np.full(4,.5),(.5-.5*recent),(.5-.5*past[i]),np.roll(weight,1)]))
            g,l=update(*low[i],X,Y)
            for phase,offset in enumerate([1,12-h]):
                x=inputs(fresh)[offset-1:offset+7]
                y=fresh[offset+h:offset+h+8,16:]
                p=x@solve(g,l);fast,cum=p.reshape(2,8,4,16)
                check(probes[i][phase],np.stack([fast,cum],-1))
                pred=np.concatenate([cum[...,None]+(fast-cum)[...,None]*w[i][None,:,None],np.zeros((8,4,16,1))],3)
                check(((pred-y.reshape(8,4,16,1))**2).mean((0,2)),row['values'][t][phase][i])
                for j in range(4):
                    for e in row['samples'][16*i+4*j:16*i+4*j+4]:
                        if e['t']!=t:continue
                        n=0 if phase else e['n']
                        check(e['teach' if phase else 'target'],y[n].reshape(4,16)[j])
                        if phase:check(e['ret'],pred[0,j,:,:7].T)
                        else:check(e['out'],pred[n,j].T)
            past[i]=summary(p-y)
            Z=((fast-cum)[...,None]*phi[None,:,None]).reshape(-1,3)
            M+=Z.T@Z;N+=Z.T@(y-(p[0]+p[1])/2).ravel()
            low[i]=update(g,l,x,y)
        A=.9*A+M;b=.9*b+N
    v=np.array(row['values'])
    check(aggregate(v,roles),row['cost'])
    check(v[8:,0].mean((0,2)),row['cost'][:2])
print('All delayed fits, upper corrections, timing, missing-value replays and examples verified')

