from run import *
from pm7.integrated.r517.relations import steps
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,y,_,_,_,T,windows,rule,view=world(k)
    p,w,z,f,rel=predict(x,y,T)
    for t,h,slots,_ in steps(x,y):
        check(h,rel[t//8-4])
        for j,l in enumerate([8,32]):
            u=x[t-l:t];v=y[t-l:t]
            H=np.array([np.eye(8),h[0],h[3],*slots])
            B=H@u.T@np.linalg.solve(u@H@u.T+.25*np.eye(l),np.broadcast_to(v,(len(H),l,8)))
            a=x[t:t+8]@B
            check(f[t:t+8,j,:3],a[:3].transpose(1,0,2))
            best=np.linalg.norm(slots[None]-T[t:t+8,None],axis=(2,3)).argmin(1)
            check(f[t:t+8,j,3],a[3+best,np.arange(len(best))])
    check(p[:,7:],f[:,:,:2].transpose(0,2,1,3).reshape(len(x),4,8))
    check(p[:,6],(p[:,1]+p[:,2])/2)
    temp=f[:,0,3]+w[:,3,None]*(f[:,1,3]-f[:,0,3])
    a=np.concatenate([f[:,0],p[:,[1,1,1]]],1)
    b=np.concatenate([f[:,1],p[:,[2,4]],temp[:,None]],1)
    check(a+w[:,:,None]*(b-a),np.concatenate([p[:,[1,2,4]],temp[:,None],p[:,[0,3,5]]],1))
    d=b-a;v=y[:,None]-a
    den=(v*v).sum(2)+((v-d)**2).sum(2)+1e-8
    e=((v*v).sum(2)-((v-d)**2).sum(2))/den
    check(z[:,:,0],1);check(z[1:,:,1],e[:-1]);check(z[1:,:,2],(7*z[:-1,:,2]+e[:-1])/8)
    check(z[:,:,3],(d*d).sum(2)/((a*a+b*b).sum(2)+1e-8))
    check(z[0,:,1:],0)
    A=np.broadcast_to(np.eye(4),(7,4,4)).copy();C=np.zeros((7,4));test=[]
    for i in range(len(y)):
        test.append((z[i]*np.linalg.solve(A,C[:,:,None])[:,:,0]).sum(1))
        design=d[i,:,:,None]*z[i,:,None,:]/np.sqrt(den[i,:,None,None])
        A+=design.transpose(0,2,1)@design
        C+=(design*v[i,:,:,None]).sum(1)/np.sqrt(den[i,:,None])
    check(np.clip(test,0,1),w)
    for e in r['samples']:
        i=e['t'];t=i//8*8
        for key,val in [('x',x[i]),('target',y[i]),('out',p[i]),('features',z[i]),('w',w[i]),('fits',f[i]),('prior',rel[t//8-4,0]),('commands',x[t-32:t]),('history',y[t-32:t])]:check(e[key],val)
    for mask,c in zip(windows,r['cost']):check(((p[mask]-y[mask,None])**2).mean((0,2)),c)
    if k==0:
        j=3800
        alt=y.copy();alt[j:]+=2
        check(predict(x,alt,T[::-1])[0][:j+1,[0,1,2,3,4,6]],p[:j+1,[0,1,2,3,4,6]])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([518,2]).integers(0,24,(50000,24))
c=np.array([r['cost'] for r in rows]);check(s['cost'],c.mean(0))
for i,j in np.ndindex(6,11):
    d=100*(c[:,i,j]-c[:,i,0])/c[:,i,j]
    check(s['effects'][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified dual solutions, sequential receiver weights, privileged isolation, examples and outcomes')
