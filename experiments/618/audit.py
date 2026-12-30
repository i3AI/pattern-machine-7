from run import *
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def replay(z,perm):
    G=np.tile(np.eye(8),(8,6,1,1));H=np.zeros_like(G)
    past=np.full((8,6),6,int);D={};log=np.zeros((8,7));idx=np.arange(8)
    for t,x in enumerate(z[:-1]):
        y=z[t+1]
        models=np.concatenate([(x[:,None,None]@np.linalg.solve(G,H))[:,:,0],x[:,None],(2*x-z[max(t-1,0)])[:,None]],1)
        keys=[[(i,*r[6-d:]) for d in range(7)] for i,r in enumerate(past)]
        a=np.array([[D.setdefault(key,np.ones(8)) for key in group] for group in keys])
        p=a/a.sum(2,keepdims=True);w=np.exp(log-log.max(1,keepdims=True))
        prior=np.einsum("id,ids->is",w/w.sum(1,keepdims=True),p)
        yield prior[idx[:,None],perm],models[idx[:,None],perm]
        win=((models-y[:,None])**2).sum(2).argmin(1)
        log=.99*log+np.log(p[idx,:,win])
        for i,j in enumerate(win):
            if j<6:G[i,j]+=np.outer(x[i],x[i]);H[i,j]+=np.outer(x[i],y[i])
            for key in keys[i]:D[key][j]+=8
        past=np.column_stack((past[:,1:],win))
def norm(a):return (a+1/a.shape[-1])/(1+a.sum(-1,keepdims=True))
def calculate(z,m,perm):
    T=np.zeros((8,8,8,8));cost=np.zeros((8,8));idx=np.arange(8)
    for t,(b,o) in enumerate(replay(z,perm)):
        v=m[t,:4];y=z[t+1]
        adj=np.argsort(np.where(np.eye(8),np.inf,cost),kind='stable')[:,:3]
        edge=np.zeros((8,8),bool);edge[idx[:,None],adj]=True
        base=np.einsum('ij,ijd->id',b,o)
        win=((o-y[:,None])**2).sum(-1).argmin(1)
        label=np.eye(8)[win]
        a=(label-b)[v]
        translated=norm(T[:,v])@o[:,None]
        d=np.einsum('js,ijsd->ijd',a,translated)
        # Validate the linear transformation separately.
        verify=np.einsum('ijab,ja,ibd->ijd',norm(T[:,v]),a,o)
        assert np.max(abs(verify-d))<1e-8
        w=edge[:,v,None]
        def avg(x):return (x*w).sum(1)/w.sum(1).clip(1)
        p=base+np.stack([avg(d),np.zeros_like(base),d.mean(1),avg(np.einsum('js,ijsd->ijd',a[[3,0,1,2]],translated))])
        yield p,b,o,edge
        pred=(base-y)[:,None]+np.einsum('js,ijsd->ijd',label-b,norm(T)@o[:,None])
        cost=.95*cost+(pred**2).sum(-1)
        T=.98*T+np.einsum('ia,jb->ijba',label,label)

r=json.loads((here/'results.json').read_text())[0]
byte,bits,z,A,perm,m=source()
files=[here/'corpus.txt',here.parent/'434'/'code.txt']
assert byte.tobytes()==b''.join(f.read_bytes()[j:j+32768] for j in range(0,131072,32768) for f in files)
eq(z@np.eye(8),bits[:, :, None,:].__matmul__(A).squeeze(2))
p,b,o,e=map(np.stack,zip(*calculate(z,m,perm)))
w=((o-z[1:,:,None])**2).sum(-1).argmin(-1)
q=np.empty((len(p),7,8,8))
q[:,:4]=np.einsum('tmij,idj->tmid',p,A)
x=(z[1:]-p[:,1]).reshape(-1,64)
C=np.eye(64)
flat=byte.flatten()
cnt=np.zeros((256,256))
code=2.*np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1)-1
eq(code[byte],bits)
tot=bits.cumsum(0).sum(1)
for i in range(len(x)):
    if i%128==0:
        if i:C+=x[i-128:i].T@x[i-128:i]
        assert np.isfinite(C).all()
    vis=m[i,:4];idx=(8*vis[:,None]+np.arange(8)).flatten()
    y=p[i,1]+(C[:,idx]@np.linalg.solve(C[np.ix_(idx,idx)],x[i,idx])).reshape(8,8)
    q[i,4]=np.einsum('ij,idj->id',y,A)
    q[i,5:]=tot[i]/(8*(i+1))
    for j in range(max(1,8*i),8*i+8):cnt[flat[j-1],flat[j]]+=1
    for j in range(8):
        if j==0 or j-1 in vis:
            a=cnt[flat[8*i+7+j]]
            q[i,6,j]=(a@code)/(1+a.sum())
I=np.arange(len(q))[:,None];J=m[:,4:]
a=q[I,:,J];y=bits[1:][I,J][:,:,None]
bad=(a>=0)!=(y>0)
loss=np.stack([np.square(a-y).mean(-1),bad.mean(-1),bad.any(-1)],2)
s=loss.mean(1)
eq(s,np.load(here/'scores.npy'))
first=here/'first_scores.npy'
if first.exists():eq(s[:,:,[0,1,2,3,5,6]],np.load(first)[:,:,[0,1,2,3,5,6]])
for d in range(2):
    g=np.where((I[:,0]>=8191)&(((I[:,0]+1)//4096)%2==d))[0]
    eq(s[g].mean(0),r['cost'][d])
    eq(s[g].reshape(12,1024,3,7).mean(1),r['windows'][d][1:])
    eq(s[max(4096*d-1,0):4096*(d+1)-1].mean(0),r['windows'][d][0])
    eq(np.eye(8)[w[g]].sum(0),r['usage'][d])
    eq((np.array(r['windows'][d])[1:,0,0]<np.array(r['windows'][d])[1:,0,1]).mean(),r['win'][d])
    k=(loss[g,:,0,0]-loss[g,:,0,1]).argmax()
    for row,(i,j) in zip(r['samples'][2*d:],[(g[0],0),(g[k//4],k%4)]):
        h=J[i,j];v=m[i,:4]
        for key,val in dict(t=i+1,site=h,prev=byte[i],visible=v,seen=byte[i+1,v],target=byte[i+1,h],bits=bits[i+1,h],pred=q[i,:,h],prob=b[i,h],opts=o[i,h]@A[h].T,peers=e[i,h],received=w[i,v]).items():eq(row[key],val)
print('618 independent replay verified')
