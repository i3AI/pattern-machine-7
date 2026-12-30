from run import *
from pm7.integrated.r519.questions import predict
from pm7.integrated.r517.relations import steps
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
rows=json.loads((here/'results.json').read_text())
for r in rows:
    a=world(r['seed']);o=r['order']
    y=np.vstack([a[(i%2)^o][1024*(i//2):1024*(i//2+1)] for i in range(8)])
    x=np.vstack([np.zeros(8),y[:-1]])
    p,w,H,log,f,L,Z=test(y)
    b,v,z,F,_=predict(y)
    check(b[:,2],p[:,0]);check(b[:,1],p[:,5]);check(v[:,[0,1,3]],w);check(z[:,[0,1,3]],Z);check(F[:,:,0],L)
    check(L[:,0]*(1-w[:,0,None])+L[:,1]*w[:,0,None],p[:,5])
    g=f[:,0]*(1-w[:,1,None,None])+f[:,1]*w[:,1,None,None]
    check(g*w[:,2,None,None]+p[:,5:6]*(1-w[:,2,None,None]),p[:,:5])
    erased={}
    for i in range(8):
        sl=slice(i*1024,(i+1)*1024)
        for t,h,_,_ in steps(x[sl],y[sl]):erased[t+sl.start]=h[0]
    for j,(t,h,slots,info) in enumerate(steps(x,y)):
        u=info['err'].argmin();l=(u+1)%len(slots)
        check(log[j],[u,l,np.count_nonzero(info['counts'])])
        check(H[j],np.stack([slots[u],slots[l],h[3],np.eye(8)*slots[u].diagonal().mean(),erased.get(t,np.zeros((8,8)))]))
        if j%29==0 or t%1024==40:
            for m,length in enumerate([8,32]):
                X=x[t-length:t];Y=y[t-length:t]
                for q,h0 in enumerate(H[j]):
                    W=h0@X.T@np.linalg.solve(X@h0@X.T+.25*np.eye(length),Y)
                    check(f[t:t+8,m,q],x[t:t+8]@W)
    for d in range(2):
        losses=((p-y[:,None])**2).mean(2).reshape(8,1024,6)[2+(o^d)::2]
        for j,sl in enumerate([slice(40,None),slice(40,128),slice(128,None)]):
            check(r['cost'][d][j],losses[:,sl].mean((0,1)))
        a=log[np.arange(8192).reshape(8,1024)[2+(o^d)::2,40:].flatten()//8-4]
        check(r['records'][d],[np.mean(a[:,0]!=a[:,1]),a[:,2].mean()])
    for e in r['samples']:
        i=e['t'];t=i//8*8;j=t//8-4
        for key,val in [('x',x[i]),('target',y[i]),('out',p[i]),('w',w[i]),('prior',H[j]),('ids',log[j]),('fits',f[i]),('local',L[i]),('features',Z[i]),('history',y[t-33:t])]:check(e[key],val)
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([520,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);c=(c[:12]+c[12:])/2
check(s['cost'],c.mean(0));check(s['records'],np.mean([r['records'] for r in rows],0))
for h,i,j in np.ndindex(2,3,6):
    v=c[:,h,i,j];d=100*(v-c[:,h,i,0])/v
    check(s['effects'][h][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified factual path, interventions, shared weights, direct kernel predictions, all scores and intervals')
