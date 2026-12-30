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
for k,r in enumerate(rows):
    R,B,U,g,noise,Q=world(k)
    state=np.array(r['trajectory']);eq(state[0],np.zeros(6))
    x=state[:,:4].reshape(-1,2,2);y=state[:,4:]
    pick=np.r_[np.zeros(1024,int),np.array(r['choices'])[:,0]]
    u=U[np.arange(N),pick]
    nx=np.stack([np.tanh(.73*x[:,j]@R[j].T+.65*u[:,j]@B[j].T+.12*y) for j in range(2)],1)
    ny=np.tanh(.7*y+.45*x.sum(1));eq(nx[:-1],x[1:]);eq(ny[:-1],y[1:])
    Y=np.tanh(.7*ny+.45*nx.sum(1));eq(Y[:-2],y[2:])
    Z=np.zeros((N,2,12));Z[:,:,:2]=nx;Z[:,:,2:4]=x;Z[:,:,4:6]=y[:,None];Z[:,:,6]=1
    V=np.c_[np.ones(N),state,u.reshape(N,-1)]
    A=np.zeros((N,2,2,12));A[:,:,:,0]=1;A[:,:,0,1:3]=x;A[:,:,0,3:5]=y[:,None];A[:,:,0,5:]=noise;A[:,:,1,1:3]=u
    H=np.zeros_like(Z);loss=[]
    for t in range(1024,N,512):
        ids=np.arange(t,t+512).repeat(16);w=U[t:t+512].reshape(-1,2,2)
        a=A[ids];a[:,:,1,1:3]=w
        v=V[ids];v[:,7:]=w.reshape(-1,4)
        z=Z[ids]
        for j in [0,1]:z[:,j,:2]=np.tanh(.73*x[ids,j]@R[j].T+.65*w[:,j]@B[j].T+.12*y[ids])
        h=np.stack([replay(A[:t,j],Z[:t,j],Q[j],a[:,j])[0] for j in (0,1)],1)
        H[t:t+512]=h[np.arange(512)*16+pick[t:t+512]]
        if 3072<=t<7168:
            sl=slice(1024,t-1);b=slice(t-513,t-1)
            truth=np.tanh(.7*ny[ids]+.45*z[:,:,:2].sum(1))
            out=[replay(H[sl],Y[sl],Q[2],h,j)[0] for j in range(2)]
            out.extend([v@solve(V[b],Y[b]),y[ids],replay(Z[sl],Y[sl],Q[2],z)[0]])
        else:
            truth=z[:,:,:2].reshape(-1,4);l=h[:,:,:2].reshape(-1,4);b=slice(t-512,t)
            out=[l,l,v@solve(V[b],nx[b].reshape(-1,4)),state[ids,:4],l]
        p=np.stack(out+[truth],1).reshape(512,16,6,-1)
        dist=np.mean((p-g[t:t+512,None,None,:p.shape[-1]])**2,3)
        selections=dist.argmin(1);eq(selections,r['choices'][t-1024:t-512])
        actual=dist[np.arange(512)[:,None],selections,5]
        loss.extend(np.stack([actual-dist[:,:,5].min(1)[:,None],actual,np.mean((p-p[:,:,5:6])**2,(1,3))],1))
        for e in r['samples']:
            i=e['t']-t
            if 0<=i<512:
                b=slice(i*16,i*16+16)
                eq(e['preds'],p[i].transpose(1,0,2));eq(e['target'],z[b]);eq(e['early'],h[b]);eq(e['actual'],truth[b]);eq(e['menu'],w[b].reshape(16,4));eq(e['goal'],g[t+i,:p.shape[-1]]);eq(e['regret'],loss[t+i-1024][0]);eq(e['choices'],selections[i])
    eq(loss,r['loss']);eq(np.vstack([np.mean(loss[a-1024:b-1024],0) for a,b in windows]),r['cost'])
draws=np.random.default_rng([591,2]).integers(0,12,(50000,12))
for i in range(1):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,4,2]):
        diff=a-a[:,:,[ref]]
        for m in range(12):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
