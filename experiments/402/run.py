from banks import *
from pm7.selective_v1 import Selective
here=Path(__file__).resolve().parent

def run(seed):
    frames,_,dial,a,t=world(seed)
    r=np.random.default_rng([seed,402]);x,y,bg=probes(r,dial)
    u,v=frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2)
    P,H=encode(x,y,8);M,G=encode(u,v,1)
    b=Bridge()
    for i in range(6144,8192,64):b.learn(M[i:i+64],P[i:i+64])
    R=b.predict(M)
    m=Selective(P[8191:12288],R[8192:12288])
    c=r.normal(size=len(t));targets=np.column_stack([t,c*bg+r.normal(0,.05,len(t))])
    tr=[slice(4096,6144),slice(12288,14336)];te=slice(14336,None)
    codes=m.predict(P[14335:],R[te])
    fake=P[14335:].copy();fake[np.arange(len(fake))%8!=0]+=100
    assert np.array_equal(codes,m.predict(fake,R[te]))
    z=np.concatenate([codes,P[te,None],np.zeros_like(P[te,None])],1)
    weights=[];blind=[];out=[];inputs=[]
    for j,d in enumerate([a,c]):
        w=fit(np.column_stack([d,d[:,None]*P])[tr[j]],targets[tr[j],j])
        wb=fit(d[tr[j],None],targets[tr[j],j])
        weights.append(w);blind.append(wb)
        X=np.concatenate([np.broadcast_to(d[te,None,None],(2048,7,1)),d[te,None,None]*z],2)
        pred=X@w;pred[:,-1]=d[te]*wb[0]
        inputs.append(X);out.append(pred)
    pred=np.stack(out,1);loss=(pred-targets[te,:,None])**2;s=loss.mean(0)
    def gate(i):
        return [s[0,i]<=.85*s[0,2],s[0,i]<=1.15*s[0,1]+.01,s[1,i]<=1.05*s[1,2]+.01]
    gates=gate(0)+[s[1,0]<=.85*s[1,1]]
    def example(i):
        q=int(14336+i);h,k=divmod(q,64)
        def bank(C,D,L,n):
            a,p,f=L[h]
            return dict(x=C[:,q*n],y=D[:,q*n],local=f[k,:,0],z=a[k],upper=p[k])
        return dict(t=q,probe=bank(x,y,H,8),motion=bank(u,v,G,1),codes=[M[q],P[q],R[q]],inputs=[v[i] for v in inputs],pred=pred[i],target=targets[q],previous=P[q-q%8-1],age=q%8+1,combined=z[i])
    return dict(seed=seed,examples=[example(i) for i in [0,7,2047,loss[:,0,0].argmax(),loss[:,1,0].argmax()]],log=np.column_stack([targets[te],pred.reshape(2048,-1)]),score=s,w=weights,blind=blind,bridge=b.unit.w,decay=m.decay,matrix=m.matrix,scalar=m.scalar,joint=m.joint,gates=gates,passes=bool(all(gates)),simple=bool(all(gate(1))),general=bool(all(gate(4))),close=bool(np.all(s[:,0]<=1.15*s[:,4]+.01)),viable=bool(max(s[1,2],s[1,5])<=.85*s[1,6] and s[0,3]<=.75*s[0,6]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40200,40220)],default=lambda x:x.tolist(),allow_nan=False))
