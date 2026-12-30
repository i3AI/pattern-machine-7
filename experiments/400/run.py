from motion import world,Path,np,json
from pm7.paired_v1 import Bank,Bridge
from pm7.phase_v1 import fit
here=Path(__file__).resolve().parent

def probes(r,dial):
    n=len(dial);x=r.normal(size=(n,4));bg=r.normal(size=n)
    for i in range(1,n):bg[i]=.94*bg[i-1]+np.sqrt(1-.94**2)*bg[i]
    h=x@np.linalg.qr(r.normal(size=(4,4)))[0]
    y=dial[:,None]*h+.6*bg[:,None]*(h@np.kron(np.eye(2),[[0,1],[-1,0]]))+r.normal(0,.10,h.shape)
    u=r.normal(size=(8,n*8,4));out=[]
    for a,z in zip(u,np.column_stack([x,y]).T):
        w=np.linalg.qr(r.normal(size=(4,2)))[0]
        out.append(a@w[:,0]+np.repeat(z,8)*(a@w[:,1])+r.normal(0,.05,len(a)))
    return u,np.array(out)[:,:,None]

def encode(x,y,k,disconnect=False):
    net=Bank(x.shape[-1],y.shape[-1]);codes=[];history=[]
    for b in range(256):
        i=slice(b*64*k,(b+1)*64*k)
        if disconnect and b>=192:break
        m,z,p,f=net.step(x[:,i],y[:,i])
        codes.append(m);history.append((z,p,f))
    return np.vstack(codes),history

def run(seed,disconnect=False):
    frames,_,dial,a,t=world(seed)
    r=np.random.default_rng([seed,400]);x,y=probes(r,dial)
    u,v=frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2)
    P,H=encode(x,y,8,disconnect);M,G=encode(u,v,1)
    def design(z):return np.column_stack([a[:len(z)],a[:len(z),None]*z])
    tr=slice(4096,6144);early=slice(6144,8192);pair=slice(8192,12288);test=slice(12288,None)
    wp=fit(design(P)[tr],t[tr]);wm=fit(design(M)[tr],t[tr]);wb=fit(a[tr,None],t[tr])
    b=Bridge();null=Bridge()
    for i in range(8192,12288,64):b.learn(M[i:i+64],P[i:i+64])
    null.learn(M[pair],r.permutation(P[pair]))
    transfer=design(b.predict(M))[test]@wp
    if disconnect:return transfer
    X=[design(c)[test] for c in [b.predict(M),null.predict(M),M,M,np.empty((len(t),0)),P]]
    W=[wp,wp,wp,wm,wb,wp];pred=np.column_stack([c@w for c,w in zip(X,W)])
    err=(pred-t[test,None])**2;s=err.mean(0)
    before=np.column_stack([t[early],design(P)[early]@wp]);old=((before[:,0]-before[:,1])**2).mean()
    gates=[s[0]<=.75*s[4],s[0]<=.8*s[1],s[0]<=.8*s[2],s[0]<=1.5*s[3]+.01,s[5]<=1.25*old+.01,s[5]<=.75*s[4]]
    def example(i):
        j=int(12288+i);h,k=divmod(j,64)
        def bank(C,D,L,n):
            z,p,f=L[h]
            return dict(x=C[:,j*n],y=D[:,j*n],local=f[k,:,0],z=z[k],upper=p[k])
        return dict(t=j,probe=bank(x,y,H,8),motion=bank(u,v,G,1),codes=[M[j],P[j],b.predict(M[j]),null.predict(M[j])],inputs=[c[i] for c in X],pred=pred[i],target=t[j])
    return dict(seed=seed,examples=[example(i) for i in [0,128,4095,err[:,0].argmax()]],weights=W,bridges=[b.unit.w,null.unit.w],log=np.column_stack([t[test],pred]),before=before,old=old,score=s,gates=gates,passes=bool(all(gates)),viable=bool(max(s[3],s[5])<=.75*s[4]),retained=bool(all(gates[4:])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40000,40020)],default=lambda x:x.tolist(),allow_nan=False))
