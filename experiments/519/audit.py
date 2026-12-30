from run import *
from pm7.integrated.r517.relations import steps
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def verify(y,parts):
    p,w,z,f,B=parts
    for i,h in enumerate([1,8]):
        x=np.roll(y,h,axis=0);x[:h]=0
        check(B[:,i],np.stack([m[0] for _,m,_,_ in steps(x,y)]))
    x=np.vstack([np.zeros(8),y[:-1]]);check(p[:,5],x)
    for j in [0,len(B)//2,len(B)-1]:
        t=32+8*j
        for l,L in enumerate([8,32]):
            u=x[t-L:t];v=y[t-L:t]
            for m,H in enumerate([np.eye(8),*B[j]]):
                check(f[t:t+8,l,m],x[t:t+8]@H@u.T@np.linalg.solve(u@H@u.T+.25*np.eye(L),v))
    a=np.concatenate([f[:,0],p[:,[1,1,2]]],1)
    b=np.concatenate([f[:,1],p[:,[6,7,3]]],1)
    check(a*(1-w[:,:,None])+b*w[:,:,None],p[:,[1,6,7,2,3,0]])
    check(p[:,4],p[:,2:4].mean(1))
    d=b-a;u=y[:,None]-a;v=y[:,None]-b
    den=(u*u+v*v).sum(2)+1e-8
    e=((u*u-v*v).sum(2))/den
    check(z[1:,:,1],e[:-1]);check(z[1:,:,2],.875*z[:-1,:,2]+.125*e[:-1])
    check(z[:,:,3],(d*d).sum(2)/((a*a+b*b).sum(2)+1e-8))
    check(z[:,:,0],1);check(z[0,:,1:],0);check(w[0],0)
    G=np.einsum('tki,tkj,tk->tkij',z,z,(d*d).sum(2)/den).cumsum(0)+np.eye(4)
    C=(z*((u*d).sum(2)/den)[:,:,None]).cumsum(0)
    check(w[1:],np.clip((z[1:]*np.linalg.solve(G[:-1],C[:-1,:,:,None])[...,0]).sum(2),0,1))
rows=json.loads((here/'results.json').read_text())
for r in rows:
    k=r['seed'];o=r['order'];a=world(k)
    y=np.vstack([a[(i%2)^o][1024*(i//2):1024*(i//2+1)] for i in range(8)])
    parts=predict(y);verify(y,parts)
    p,w,z,f,B=parts
    if k==0:
        altered=y.copy();altered[3136:]+=2;check(p[:3137],predict(altered)[0][:3137])
    fresh=[predict(v) for v in np.split(y,8)]
    for v,val in zip(np.split(y,8),fresh):verify(v,val)
    pred=np.concatenate([p,np.vstack([v[0][:,0] for v in fresh])[:,None]],1)
    loss=((pred-y[:,None])**2).mean(2).reshape(8,1024,9)
    for d in range(2):
        for m,(vis,age) in enumerate([(slice(1,None),slice(40,None)),(slice(0,1),slice(None)),(slice(1,2),slice(40,128)),(slice(2,None),slice(40,128)),(slice(None),slice(None))]):
            check(loss[d^o::2][vis,age].mean((0,1)),r['cost'][d][m])
            check(w.reshape(8,1024,6)[d^o::2][vis,age].mean((0,1)),r['weight'][d][m])
    for e in r['samples']:
        i=e['t'];t=i//8*8;j=i%1024
        for key,v in [('x',y[i-1]),('history',y[t-32:t]),('target',y[i]),('out',pred[i]),('w',w[i]),('features',z[i]),('fits',f[i]),('prior',B[t//8-4]),('resetprior',fresh[i//1024][-1][j//8-4])]:check(e[key],v)
        for v,ex in zip(fresh[i//1024],e['reset']):check(v[j],ex)
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([519,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);c=(c[:12]+c[12:])/2
check(s['cost'],c.mean(0));check(s['weights'],np.mean([r['weight'] for r in rows],0))
for h,i,j in np.ndindex(2,5,9):
    v=c[:,h,i,j];d=100*(v-c[:,h,i,0])/v
    check(s['effects'][h][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified stream orders, delays, prefix solves, receiver fits, examples and intervals')
