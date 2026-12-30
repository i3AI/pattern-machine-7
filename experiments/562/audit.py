from run import *
A,B,C,rows=[json.loads((here.parent/n/'results.json').read_text()) for n in ('558','559','561','562')]
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
s=json.loads((here/'estimates.json').read_text())
for key,v in estimate(rows).items():check(v,s[key])
def fit(X,Y,n):
    x=X[:n];y=Y[:n];w=.9**np.arange(n-1,-1,-1)[:,None]
    return np.stack([np.linalg.solve(x.T@(x*w)+(.1+.9**n)*np.eye(8),x.T@(w*y)),np.linalg.solve(x.T@x+1.1*np.eye(8),x.T@y)])
def rebuild(X,Y):
    start=len(X)//8*7
    entry=((X[start:start+8]@fit(X,Y,start)-Y[start:start+8])**2).mean((1,2))
    recent=np.mean([(X[i]@fit(X,Y,i)-Y[i])**2 for i in range(len(X)-8,len(X))],(0,2))
    return fit(X,Y,len(X)),[1,*[(x[0]-x[1])/(x.sum()+1e-8) for x in [recent,entry]]]
for r,a,b in zip(rows,A,B):
    k,d=r['seed'],r['d']
    teacher=next(x for x in C if x['d']!=d and x['seed']==(k+1)%12)
    beta=teacher['coeff'][47];check(beta,r['beta'])
    constant=np.mean(np.array(teacher['weights'])[8:,:,:,0]);check(constant,r['constant'])
    for j in range(2):
        data,x,target=inputs(k,d,j,a)
        M,f=zip(*[rebuild(X,Y) for X,Y in data])
        f=np.array(f);check(f,r['features'][j])
        w=(.5+f@beta).clip(0,1)
        frac=np.column_stack([w,[1,1],[0,0],[.5,.5],.5-.5*f[:,1],[constant]*2,w[::-1]])
        check(frac,r['weights'][j])
        X=small(pair(x))[64:320]
        z=np.stack([v*(X@M[0][0])+(1-v)*(X@M[0][1]) for v in frac[0]])
        out=np.stack([v*(u@M[1][0])+(1-v)*(u@M[1][1]) for v,u in zip(frac[1],z)]+[np.zeros_like(target)],1)
        check(((out-target[:,None])**2).mean(2),r['values'][2*j])
        E,g=old.tasks(k,d,j);H=np.array(b['practice'][j]['model'])
        state=actual=np.zeros((8,16))
        for t,q in enumerate(g):
            scores=(.8*state+out[t])@q
            a1=np.argmin(np.abs(scores[:,None]+np.r_[H@q,-H@q]-.04),1)
            check(a1,r['acts'][j][t])
            state=.8*state+keys[a1]@H;actual=.8*actual+keys[a1]@E
            hits=(actual+target[t])@q
            check((hits-.04)**2,r['values'][2*j+1][t])
            for e in r['samples'][3*j:3*j+3]:
                if e['t']==t:
                    check(e['msg'],z[:,t]);check(e['out'],out[t]);check(e['target'],target[t]);check(e['hits'],hits);check(e['pred'],(out[t]+state)@q)
    check(np.mean(r['values'],1),r['cost'])
print('All frozen advisers, window fits, weights, decisions and summaries verified')

