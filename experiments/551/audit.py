from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
for name,c in estimate(rows).items():
    for a,b in zip(c,s[name]):check(a,b)
def fit(X,Y):
    n=len(X);W=.9**np.arange(n-1,-1,-1)[:,None]
    return np.linalg.solve(X.T@(X*W)+(.1+.9**n)*np.eye(X.shape[1]),X.T@(Y*W))
for r in rows:
    y,m,o=world(r['seed'],r['d'])
    altered=y.copy();altered[~m]=999
    samples={e['t']:[] for e in r['samples']}
    for l,e in enumerate(r['samples']):samples[e['t']].append((l//8,l//4%2,e))
    losses=[];seen=[]
    for t,x,outputs in network(altered,m):
        if 1<=t%64<=44:
            seen.append([[[np.mean((v-y[t+h,j])**2) for v in [outputs[j][i][0],x[j,-1]]] for i,h in enumerate([1,3])] for j in [0,1]])
        if 48<=t%64<=60:
            j=int(np.where(~m[t])[0][0])
            for i,h in enumerate([1,3]):
                s1,z,v,f,fr=outputs[1-j][i]
                P=np.vstack([v,fr,outputs[j][i][0],np.zeros(16),o[t,i,j]])
                losses.append([t,j,i,*np.mean((P-y[t+h,j])**2,1)])
                for dest,l,e in samples.get(t,[]):
                    if dest!=j or i!=l:continue
                    for key,obj in zip(['x','out','s','z','f','target','other'],[x,P,s1,z,f,y[t+h,j],y[t+h,1-j]]):check(e[key],obj)
                    u=1-j
                    times=np.arange(1,t-h+1)
                    starts=times[m[times,u]&m[times-1,u]]
                    for b,(dst,cols) in enumerate([(u,32),(j,8)]):
                        a=starts[m[starts+h,dst]]
                        if b:X=y[a,u].reshape(-1,8,2).mean(2);q=z[1]
                        else:X=np.column_stack([y[a-1,u],y[a,u]]);q=x[u].ravel()
                        check(q@fit(X,y[a+h,dst]),v[1] if b else s1)
    check(losses,r['values']);check(seen,r['visible'])
    check(np.mean(seen,0).reshape(4,2),r['cost'][24:])
    for j in (0,1):
        for i in (0,1):
            a=np.array([v[3:] for v in losses if v[1:3]==[j,i]]).reshape(10,13,7)
            check([g.mean((0,1)) for g in [a,a[:2],a[2:6],a[6:],a[6:7],a[7:]]],r['cost'][12*j+6*i:12*j+6*i+6])
print('All masked replays, visible and hidden splits, 768 direct fits, examples and paired estimates verified')

