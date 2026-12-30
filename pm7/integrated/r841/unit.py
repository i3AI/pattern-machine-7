from pm7.integrated.r839.unit import vector,adjust,np

def forward(old,y,visible):
    W=old['fast'].copy()
    U=old['slow'].copy()
    h=old['past'].copy()
    buf=np.vstack([old['tail'],np.where(visible,y-.5,0.)])
    Q=np.column_stack([buf[:-2],buf[1:-1],np.ones(len(y))])
    F=[];A=[];H=[]
    for i in range(0,len(y),16):
        u=vector(h)
        a=np.clip(U@u,-.5,.5)
        A.append(a);H.append(h.copy())
        for j in range(i,i+16):
            p=np.clip(.5+W@Q[j],0,1)
            F.append(p)
            adjust(W,Q[j],np.where(visible[j],y[j]-p,0.))
        count=visible[i:i+16].sum(0)
        act=buf[i+2:i+18].sum(0)/np.maximum(1,count)
        adjust(U,u,(act-a)*(count>0))
        h[0]=h[1];h[1]=act
    return dict(F=np.stack(F).reshape(-1,16,12),A=np.stack(A),H=np.stack(H),fast=W,slow=U,past=h,tail=buf[-2:],Q=Q)


from pm7.integrated.r840.unit import features
def forecast(x,v,h,D,k):
    z=np.where(v,x-.5,0.).transpose(0,2,1)
    q=np.ones((len(x),12,33))
    q[:,:,:32]=0
    q[2:,:,:16]=z[:-2];q[2:,:,16:32]=z[1:-1]
    y=np.where(h,x-.5,0.).transpose(0,2,1)*4
    r=np.random.default_rng([841,k,2]).normal(size=16)
    r/=np.linalg.norm(r)
    B=np.zeros((33,16));dirs=np.zeros((4,16))
    out=[];maps=[];axes=[]
    for i in range(len(x)):
        if i and i<=384 and i%16==0:
            u=q[2:i].reshape(-1,33);w=y[2:i].reshape(-1,16)
            g=u.T@u
            B=np.linalg.solve(g+.01*len(u)*np.eye(33),u.T@w)
            def top(c):return np.linalg.eigh(c)[1][:,-1]
            dirs=np.stack([top(B.T@g@B),np.ones(16)/4,top(w.T@w),r])
        maps.append(B);axes.append(dirs)
        f=(q[i]@B).T
        p=dirs[:,:,None]*(dirs@f)[:,None,:]
        out.append(np.clip(np.concatenate([p,np.stack([f,np.broadcast_to(f.mean(1,keepdims=True),f.shape),np.broadcast_to(D['A'][i],f.shape),np.zeros_like(f)])])+.5,0,1))
    return dict(advance=np.stack(out),maps=np.stack(maps),axes=np.stack(axes),hist=q)
def repair(x,visible,teach,D):
    common,extra,local=features(x,visible,D)
    gram=np.zeros((8,10,10));cross=np.zeros((8,10))
    history=[];out=[];weights=[]
    for i,f in enumerate(D['F']):
        q=np.empty((8,16,12,10))
        q[:,:,:,:9]=common[i]
        q[:,:,:,9]=D['advance'][i]-.5
        w=np.linalg.solve(gram+np.eye(10)*.01*max(1,48*len(history)),cross[:,:,None])[:,:,0]
        weights.append(w)
        p=np.clip(f+np.einsum('ktji,ki->ktj',q,w),0,1)
        out.append(p)
        if i>=384:continue
        a=q[:,teach[i]]
        err=x[i][teach[i]]-f[teach[i]]
        g=a.transpose(0,2,1)@a;c=a.transpose(0,2,1)@err
        gram+=g;cross+=c;history.append((g,c))
        if len(history)>128:
            g,c=history.pop(0);gram-=g;cross-=c
    return dict(P=np.stack(out),w=np.stack(weights),gram=gram,cross=cross,grams=np.stack([a for a,b in history]),crosses=np.stack([b for a,b in history]))

