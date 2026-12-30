from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
def trace(x,r):
    return np.column_stack([np.convolve(a,np.sqrt(1-r*r)*r**np.arange(128))[:len(a)] for a in np.vstack([np.zeros(4),x[:-1]]).T])
for r in rows:
    k=r['seed'];d=r['d']
    (X,R,z,M,E,L,a,show),y,b=world(k,d)
    rng=np.random.default_rng([576,k,d]);u=rng.choice([-1.,1.],(3072,d))
    eq(z,u[:,:4]);eq(M,trace(z,.75))
    eq(y,((M[:,1]*z[:,0]+M[:,3]*z[:,2])+(M[:,2]*z[:,3]-M[:,0]*z[:,1]))*.5)
    A=np.linalg.qr(rng.normal(size=(d,d)))[0];B=np.array([np.cos((np.arange(d)+.5)*l*np.pi/d) for l in rng.permutation(d)])
    B/=np.linalg.norm(B,axis=1,keepdims=True)
    for j,map in enumerate((A,B)):
        eq(X[b==j,j*d:(j+1)*d],u[b==j]@map)
        eq(X[b==j,(1-j)*d:(2-j)*d],0)
    eq(R,X@np.vstack([np.linalg.qr(rng.normal(size=(d,4)))[0] for _ in range(2)]))
    eq(E,z+.6*rng.normal(size=z.shape));eq(a,rng.choice([-1,1],len(z)));eq(L,a*y+.15*rng.normal(size=len(z)))
    eq(b,np.repeat([0,1,0,1],[1024,1024,512,512]))
    take=np.ones(len(z),bool);take[1:]=(z[1:,0]+z[:-1,1])!=2
    eq(show,take&~b)
    pred=np.empty_like(z)
    for j in [0,1]:
        G=1.1*np.eye(d);H=np.zeros((d,4))
        for t in np.flatnonzero(b==j):
            v=X[t,j*d:(j+1)*d]
            pred[t]=v@np.linalg.solve(G,H)
            G+=np.outer(v,v);H+=np.outer(v,E[t])
    P=trace(pred,.6);O=trace(E,.6)
    U=np.stack([pred,pred,R,pred,pred,pred,z,R],1)
    V=np.stack([P,O,trace(R,.6),np.vstack([np.zeros((8,4)),P[:-8]]),P*0,P,M,O],1)
    features=np.concatenate([U,V,(U[:,:,:,None]*V[:,:,None,:]).reshape(len(z),8,16)],2)
    features[:,5,8:]=0
    G=np.tile(1.1*np.eye(24),(8,1,1));H=np.zeros((8,24,1));out=np.zeros((len(z),9));last=0.
    for t in range(len(z)):
        if t>=4 and show[t-4]:
            F=features[t-4]
            last=L[t-4]*a[t-4]
            G+=F[:,:,None]*F[:,None,:];H+=F[:,:,None]*last
        out[t,:8]=(features[t,:,None,:]@np.linalg.solve(G,H))[:,0,0];out[t,8]=last
    eq(r['out'],out);eq(y,r['target'])
    for e in r['examples']:
        t=e['t']
        for key,val in dict(x=X[t,int(b[t])*d:(int(b[t])+1)*d],p=pred[t],F=features[t,:,:8],out=out[t],repeat=out[t,8],action=a[t],target=y[t],early=z[t],read=E[t],late=L[t],visible=show[t]).items():eq(e[key],val)
    ids=[np.arange(l,h) for l,h in [(512,1024),(1024,1152),(1536,2048),(2048,2176),(2560,3072)]]+[np.flatnonzero((np.arange(len(z))>=512)&~b&~take)]
    for h,ix in enumerate(ids):
        eq(len(ix),r['counts'][h])
        p=np.array(r['out'])[ix];v=y[ix,None]
        eq(np.mean((p-v)**2,0),r['cost'][2*h]);eq(np.mean(np.abs(v)-v*np.where(p<0,-1,1),0),r['cost'][2*h+1])
    assert r['win']==[r['cost'][l][0]<r['cost'][l][1] for l in (4,10)]
draw=np.random.default_rng([576,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,6]):
        d=a-a[:,:,j,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Reconstructed both ports, all predictions from dense solves, masks, traces, outcomes and estimates')
