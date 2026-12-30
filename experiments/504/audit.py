from run import *
from pm7.integrated.r503.continual import run_stream
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-7)
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,times,edges=world(k)
    for t in times:x[t+1:t+128]=np.nan
    rng=np.random.default_rng([504,k,2]);Q,R=np.linalg.qr(rng.normal(size=(64,8)));Q*=np.sign(R.diagonal())
    X=[np.eye(n+1).tolist() for n in (8,8,8,8,64,64,0)]
    Y=[]
    m=Replace(x);start=512
    for j,(s,b,t) in enumerate(zip(run_stream(x,times),r['probes'],times,strict=True)):
        m.update(x[start:t+1])
        start=t+128
        assert t==b['t']
        h=sum(t>=edges)
        assert b['phase']==(h if t+144<=edges[h] else -1)
        p=rng.permutation(8)
        w=s['input'][3]
        check(s['raw'][3],x[start]@m.W)
        z=sum(w[i]*m.W[i] for i in p).ravel()
        raw=np.mean([np.outer(x[i],x[i+1]) for i in range(t-32,t)],0).ravel()
        feat=[w*8,w[p]*8,Q.T@z*4,Q.T@raw*4,z*4,raw*4,[]]
        pred=[]
        for i,f in enumerate(feat):
            check(f,b['msg'][i])
            design=np.array(X[i])
            f=np.r_[1.,f]
            # Solve the dual prediction vector on all available earlier rows.
            if j:
                dual=design@np.linalg.solve(design.T@design,f)
                mat=dual[-j:]@np.array(Y)
                pred.append(x[start]@mat.reshape(8,8))
            else:pred.append(np.zeros(8))
            X[i].append(f)
        check(pred,b['out']);check(x[start],b['x']);check(x[start+1],b['target'])
        check(((pred-x[start+1])**2).mean(1),b['cost'])
        mat=np.mean([np.outer(x[i],x[i+1]) for i in range(start,start+16)],0)
        check(mat,b['mat']);Y.append(mat.ravel())
    if k%6==5:print(k,flush=True)
idx=np.random.default_rng([504,3]).integers(0,24,(50000,24))
for z,cut in zip(json.loads((here/'estimates.json').read_text()),[slice(-32,None),slice(8)]):
    c=np.array([[[b['cost'] for b in r['probes'] if b['phase']==j][cut] for j in range(3)] for r in rows]).mean(2)
    for j,a in enumerate([*c.transpose(1,0,2),c.mean(1)]):
        check(a.mean(0),z['cost'][j])
        for l in range(7):
            for h in range(7):
                d=100*(a[:,h]-a[:,l])/a[:,h]
                check([d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()],z['effects'][j][l][h])
print('checked r503 weights and fast responses, permuted functions, hidden-frame removal, all forecasts and intervals')
