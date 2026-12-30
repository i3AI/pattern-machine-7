from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
refs=json.loads((here.parent/'577/results.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-6)
def trace(x):
    return np.column_stack([np.convolve(np.r_[0,v[:-1]],np.sqrt(1-.94**2)*.94**np.arange(len(x)))[:len(x)] for v in x.T])
for i,ref in enumerate(refs):
    k,d=ref['seed'],ref['d']
    data,clean,y,port=old.world(k,d)
    out,p,_,frames=old.learn(*data)
    eq(out,ref['out']);p=p[2048:]
    mix=np.linalg.qr(np.random.default_rng([577,k,d]).normal(size=(12,12)))[0]
    z=np.rint(clean[2048:]@mix.T)
    rng=np.random.default_rng([578,k,d]);Q=np.linalg.qr(rng.normal(size=(4,4)))[0]
    noise=.15*rng.normal(size=64)
    for j,r in enumerate([rows[i],rows[i+24]]):
        assert (k,d,j)==(r['seed'],r['d'],r['case'])
        u=z[:,j*4:j*4+4]
        target=np.einsum('ij,jk,ik->i',u,Q,trace(u))/2
        eq(target,r['target'])
        a=data[2][2048:2112]
        eq(a*target[:64]+noise,r['labels'])
        eq(np.corrcoef(y[2127:],target[79:])[0,1],r['correlation'])
        assert 2111+16==2127
        inputs=[p@frames[2048][0],out[2048:,:1],p,p@data[-2],p@mix.T[:,j*4:j*4+4],u]
        for h,x in enumerate(inputs):
            v=trace(x)
            X=np.c_[x,v,np.einsum('ij,ik->ijk',x,v).reshape(len(x),-1)]
            K=X[:64]@X[:64].T
            pred=X[79:]@X[:64].T@np.linalg.solve(K+1.1*np.eye(64),target[:64]+a*noise)
            eq(pred,np.array(r['est'])[:,h])
            for e in r['samples']:
                t=e['t'];eq(x[t-2048],e['current'][h]);eq(v[t-2048],e['past'][h])
                eq(pred[t-2127],e['pred'][h])
                for name,val in dict(target=target[t-2048],sensor=data[0][t].reshape(2,d)[int(port[t])],early=p[t-2048],actual=clean[t],read=data[1][t],prior=out[t,0],oldTarget=y[t]).items():eq(e[name],val)
        eq(np.array(r['est'])[:,-1],0)
        for h,ix in enumerate([~port[2127:],port[2127:]]):
            assert ix.sum()==[433,512][h]
            pred=np.array(r['est'])[ix];Y=target[79:][ix,None]
            eq(np.square(pred-Y).mean(0),r['cost'][2*h])
            eq((np.abs(Y)-Y*np.where(pred>=0,1,-1)).mean(0),r['cost'][2*h+1])
        assert r['win']==[r['cost'][2][0]<r['cost'][2][h] for h in (1,2,3)]
draw=np.random.default_rng([578,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,2,4,5]):
        d=a-a[:,:,j,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('First-task reproduction, target convolution, dual ridge forecasts, windows, examples and intervals verified')
