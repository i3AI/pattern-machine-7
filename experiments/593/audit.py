from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def lift(x):
    u,v=x[...,0,:],x[...,1,:]
    return np.concatenate([u,v,np.einsum('...i,...j->...ij',u,v).reshape(u.shape[:-1]+(u.shape[-1]**2,))],-1)
def solve(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
def replay(x,y,R,test,mode=0):
    comp=[];train=[]
    for j in range(2):
        if mode in [1,3]:P=np.eye(12)[:,:12 if mode==1 else 4]
        else:
            b=x[:,1-j]@R[1-j]
            if mode==2:b=np.roll(b,1,axis=0);b[0]=0
            target=np.einsum('bi,bj->bij',y,b).reshape(len(x),-1)
            P=np.linalg.svd(solve(x[:,j],target),full_matrices=False)[0][:,:4]
        comp.append(test[:,j]@P);train.append(x[-512:,j]@P)
    h=np.stack(comp,axis=1)
    return lift(h)@solve(lift(np.stack(train,axis=1)),y[-512:]),h
prior=json.loads((here.parent/'591'/'results.json').read_text())
for k,r in enumerate(rows):
    R,B,U,g,noise,Q,X,Y,A,Z,lo,D,probes,u,pnoise=world(k,prior[k])
    eq(B[0],np.array([[0,-1],[1,0]])@prev.src.world(k)[1][0])
    eq(D,solve(np.c_[Y[2050:3073],Y[2049:3072],X[2049:3072,1],np.ones(1023)],X[2049:3072,0]))
    a=np.array(r['states']);eq(a[0],np.r_[X[-1].ravel(),Y[-1]])
    x=a[:,:4].reshape(-1,2,2);y=a[:,4:];t=np.arange(3072,5120)
    pick=np.array(r['actions']);p=U[t,pick]
    for j in (0,1):eq(x[1:,j],np.tanh(.73*x[:-1,j]@R[j].T+.65*p[:,j]@B[j].T+.12*y[:-1]))
    eq(y[1:],np.tanh(.7*y[:-1]+.45*x[:-1].sum(1)))
    est=np.vstack([x[0,0],(np.c_[y[2:],y[1:-1],x[1:-1,1],np.ones(2047)]@D).clip(-1,1)])
    eq(est,r['estimated'])
    def encode(x,y,u,f):
        a=np.zeros((len(x),2,12));a[:,:,0]=1;a[:,0,1:3]=x;a[:,0,3:5]=y;a[:,0,5:]=f;a[:,1,1:3]=u
        return a
    def early(j,input):return replay(A[:2048,j],Z[:2048,j],Q[j],input)[0][:,:2]
    def rep(a):return a.repeat(16,axis=0)
    history=encode(est[:-1],y[:-2],p[:-1,0],noise[t[:-1],0])
    belief=np.vstack([est[0],early(0,history).clip(-1,1)])
    out=np.hstack([early(j,encode(rep(v),rep(y[:-1]),U[t,:,j].reshape(-1,2),rep(noise[t,j]))) for j,v in enumerate([belief,x[:-1,1]])])
    eq(pick,np.linalg.norm(out.reshape(-1,16,4)-g[t,None],axis=-1).argmin(1))
    V=rep(probes[:,:6]);buttons=u.reshape(-1,2,2)
    test=[encode(V[:,2*j:2*j+2],V[:,4:],buttons[:,j],rep(pnoise[:,j])) for j in (0,1)]
    true=np.hstack([np.tanh(.73*V[:,2*j:2*j+2]@R[j].T+.65*buttons[:,j]@B[j].T+.12*V[:,4:]) for j in (0,1)])
    common=early(1,test[1]);pred=[]
    for v in [est,None,np.vstack([est[0],est[:-1]]),x[:-1,0]]:
        if v is None:z=early(0,test[0])
        else:
            c=encode(v[:-1],y[:-2],p[:-1,0],noise[t[:-1],0])
            teach=np.c_[v[1:],v[:-1],y[:-2],np.ones(2047),np.zeros((2047,5))]
            z=replay(np.vstack([A[:2048,0],c]),np.vstack([Z[:2048,0],teach]),Q[0],test[0])[0][:,:2]
        pred.append(np.c_[z,common])
    M=solve(np.c_[np.ones(2047),est[:-1],a[:-2,2:],p[:-1].reshape(-1,4)][-512:],np.c_[est[1:],x[1:-1,1]][-512:])
    pred.insert(3,np.c_[np.ones(len(V)),V,buttons.reshape(-1,4)]@M);pred.append(true)
    pred=np.stack(pred,axis=1).reshape(512,16,6,4).transpose(0,2,1,3)
    truth=true.reshape(-1,16,4);goals=probes[:,6:]
    ids=np.linalg.norm(pred-goals[:,None,None],axis=-1).argmin(2);eq(ids,r['choices'])
    dist=(truth-goals[:,None])**2;app=dist[np.arange(512)[:,None],ids]
    err=np.mean((pred-truth[:,None])**2,2)
    loss=np.stack([err[:,:,:2].mean(2),app.mean(2)-dist.mean(2).min(1)[:,None],err[:,:,2:].mean(2),app[:,:,:2].mean(2)],1)
    eq(loss,r['loss']);eq(loss.mean(0),r['cost'])
    for e in r['samples']:
        i=e['t'];eq(e['actual'],truth[i]);eq(e['preds'],pred[i]);eq(e['choices'],ids[i]);eq(e['state'],probes[i,:6]);eq(e['goal'],goals[i]);eq(e['menu'],u[i].reshape(16,4));eq(e['regret'],loss[i,1])
draws=np.random.default_rng([593,2]).integers(0,12,(50000,12))
for i in range(1):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,4,3]):
        diff=a-a[:,:,[ref]]
        for m in range(4):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
