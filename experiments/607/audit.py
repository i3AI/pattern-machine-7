from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
old=json.load(open(here.parent/'606'/'results.json'))
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
for k,row in enumerate(rows):
    z,q,G,H=src.source(k)
    t=np.arange(768,len(z)-4);x=z[t];prev=z[t-1]
    a=list(src.stream(z,G,H));c=list(src.stream(z[768:],np.array([np.eye(8)]*3),np.zeros_like(H)))
    near=np.array([a[i][0][0] for i in t]);p=np.array([a[i][3][0] for i in t])
    eq(((near-z[t+1])**2).mean((1,2)),np.array(old[k]['loss'])[:,2,0])
    eq(((np.array([r[0][0] for r in c[:len(t)]])-z[t+1])**2).mean((1,2)),np.array(old[k]['loss'])[:,2,1])
    cuts=np.percentile(abs(z[1:768]-z[:767]).mean(-1),[20,40,60,80])
    speed=(abs(x-prev).mean(-1)[...,None]>cuts).sum(2)
    A=np.stack([p,np.eye(5)[[a[i-1][2] for i in t]],p[:,(np.arange(8)+1)%8],np.eye(5)[speed],np.full_like(p,.2),np.array([r[3][0] for r in c[:len(t)]])],1)
    eq(A.sum(-1),1)
    f=np.concatenate((x,prev),2);y=z[t+4]
    expert=np.zeros((len(t),6,5,8,8))
    for i in range(4,len(x),16):
        train=np.arange(0,i-3,16);assert train[-1]+4==i
        u=f[train].reshape(-1,16);v=(y[train]-x[train]).reshape(-1,8)
        for j in range(6):
            for b in range(5):
                scale=np.sqrt(A[train,j,:,b]).reshape(-1,1)
                w=np.linalg.lstsq(np.vstack((scale*u,np.eye(16))),np.vstack((scale*v,np.zeros((16,8)))),rcond=None)[0]
                expert[i:i+16,j,b]=f[i:i+16]@w
    expert+=x[:,None,None]
    pred=np.einsum('thib,thbid->thid',A,expert)
    true=(q[t]@y[...,None])[...,0];pick=(q[t,None]@pred[...,None])[...,0].argmax(-1)
    reg=true.max(-1)[:,None]-true[np.arange(len(t))[:,None,None],np.arange(8),pick]
    err=((pred-y[:,None])**2).mean(-1)
    loss=np.stack([err.mean(2),reg.mean(2)],1)
    eq(loss,np.array(row['loss'])[:,:,:6]);eq(np.array(row['loss'])[:,:,6:],np.array(old[k]['loss'])[:,:2][:,:,[4,0]])
    for n in range(6):
        g=[i-768 for b in range(4,12) if (2 if b%2 else (b//2+k)%2)==n%3 for i in range(192*b,192*b+(48 if n>=3 else 188)) if i>=784]
        eq(np.mean(np.array(row['loss'])[g],0),row['cost'][n]);eq(A[g].mean((0,2)),row['mass'][n])
        direct=np.stack([f,np.concatenate((x,near),2)],1)
        def base(i):
            train=np.arange(0,i-3,16);out=[]
            for m in range(2):
                w=np.linalg.lstsq(np.vstack([direct[train,m].reshape(-1,16),np.eye(16)]),np.vstack([(y[train]-x[train]).reshape(-1,8),np.zeros((16,8))]),rcond=None)[0]
                out.append(x[i]+direct[i,m]@w)
            return np.stack(out)
        for e in row['samples'][2*n:2*n+2]:
            i=e['t']-768;j=e['site'];assert i in g
            b=base(i)[:,j];allp=np.vstack([pred[i,:,j],b])
            for name,val in dict(x=z[t[i]-1:t[i]+1,j],target=y[i,j],pred=allp,weights=A[i,:,j],near=near[i,j],expert=expert[i,0,:,j],pick=(allp@q[t[i],j].T).argmax(1),true=true[i,j]).items():eq(e[name],val)
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([607,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,1,6)):
    for j in range(6):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
