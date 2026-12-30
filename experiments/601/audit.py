from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=2e-9)
def ridge(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
def reconstruct(mem,key,h,truth,R):
    pred=np.zeros((8,196,truth.shape[-1]))
    if key in mem:
        a,b=mem[key];z=[]
        for j in (0,1):
            W=ridge(a[:,j],np.einsum('ij,ik->ijk',a[:,1-j]@R[1-j],b).reshape(len(a),-1))
            U=np.linalg.eigh(W@W.T)[1][:,-4:]
            z.append(np.concatenate([a[-512:,j],h[:,:,j].reshape(-1,12)])@U)
        x,y=z
        f=np.c_[x,y,np.einsum('ni,nj->nij',x,y).reshape(len(x),16)]
        n=len(x)-1568
        pred=(f[n:]@ridge(f[:n],b[-512:])).reshape(pred.shape)
    a=h[mask].reshape(64,2,12);b=truth.reshape(64,-1)
    if key in mem:
        a=np.vstack((mem[key][0],a));b=np.vstack((mem[key][1],b))
    mem[key]=a[-4096:],b[-4096:]
    return pred
for k,row in enumerate(rows):
    f=src.old.world(k).reshape(-1,3,28,28)
    i,j=np.divmod(np.arange(196),14)
    def patch(a,d,full=True):
        return np.stack([a[..., (d*i+m)%(14*d),(d*j+n)%(14*d)] for m in range(-1,3) for n in range(-1,3) if (m in (0,1) or n in (0,1)) and (full or m in (0,1) and n in (0,1))],-1)
    x=4*patch(f[:,:2]-.5,2).transpose(0,2,1,3)
    a,b,y=patch(f,2,False).transpose(1,0,2,3)
    rng=np.random.default_rng([601,k]);order=np.array([rng.permutation(196) for _ in f])
    R=[np.linalg.qr(rng.normal(size=(12,8)))[0] for _ in range(4)]
    q=rng.normal(size=(384,8,196));q/=np.sqrt((q*q).sum(-1,keepdims=True))
    mem={};loss=[]
    for t in range(0,384,8):
        sl=slice(t,t+8);mask=np.arange(8)[:,None],order[sl,:8]
        move=np.abs(a[sl]-b[sl]).mean(2)
        def around(m):return patch(m.reshape(8,14,14),1)
        def check(tag):
            p=np.clip(b[sl]+.25*reconstruct(mem,(tag,0),x[sl],4*(y[sl]-b[sl])[mask],R),0,1)
            change=abs(p-b[sl]).mean(2)
            H=np.stack((around(change),around(move)),2)
            u=[H]
            if tag==2:
                u.extend([H[:,:,:,[3]*12],np.stack((around(abs(b[sl]-.5).mean(2)),around(move)),2)])
            return p,[reconstruct(mem,(tag,l+1),4*h,100*((p-y[sl])**2).mean(2)[mask][...,None],R[2:])[...,0] for l,h in enumerate(u)]
        p,(u,l,r)=check(2);d,(v,)=check((k+t//64)%2)
        if t<128:continue
        for z in range(8):
            h=t+z;ids=order[h]
            scores=[u[z],l[z],r[z],u[z].reshape(14,14)[:,np.arange(14)-5].flatten(),move[z],np.zeros(196),move[z],v[z],np.mean((p[z]-y[h])**2,1)]
            take=[sorted(ids[8:],key=lambda j:-s[j])[:16] for s in scores]
            eq(take,row['masks'][h-128])
            pre=np.array([p[z]]*6+[b[h],d[z],p[z]])
            out=pre.copy()
            for o,m in zip(out,take):
                idx=list(ids[:8])+m;assert len(set(idx))==24;o[idx]=y[h,idx]
            act=np.argmax(q[h]@(out.mean(2)-.5).T,axis=0);actual=q[h]@(y[h].mean(1)-.5)
            loss.append([np.mean((out-y[h])**2,(1,2)),actual.max()-actual[act],np.mean((pre-y[h])**2,(1,2))])
            for e in row['samples']:
                if e['t']==h:
                    for key,val in dict(input=f[h,:2],target=f[h,2],before=src.image(pre[[0,7]]),out=src.image(out),true=actual,action=act,scores=scores,take=take,audit=ids[:8]).items():eq(e[key],val)
    eq(loss,row['loss']);loss=np.array(loss).reshape(4,64,3,9)
    eq(row['cost'],[loss[j::2,:m].mean((0,1)) for m in (64,8) for j in (k%2,1-k%2)])
    for j in range(4):
        vals=loss[j,:,0,0]-loss[j,:,0,4]
        assert [e['t']%64 for e in row['samples'] if e['t']//64==2+j]==[0,vals.argmax()]
    print(k,'checked',flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([601,2]).integers(12,size=(50000,12))
for ix,j in enumerate((0,7,8)):
    v=a-a[...,[j]]
    lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
    eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix])
print('verified')
