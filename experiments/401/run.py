from banks import *
from pm7.trust_v1 import Trust
here=Path(__file__).resolve().parent

def run(seed):
    frames,_,dial,a,t=world(seed)
    rng=np.random.default_rng([seed,401])
    primary=dial.copy()
    primary[16384:20480]=world(seed+100000)[2][16384:20480]
    t=t+a*(primary-dial)
    x,y=probes(rng,primary)
    u,v=frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2)
    P,H=encode(x,y,8);M,G=encode(u,v,1)
    tr=slice(4096,6144)
    w=fit(np.column_stack([a[tr],a[tr,None]*P[tr]]),t[tr])
    b=Bridge()
    for i in range(8192,12288,64):b.learn(M[i:i+64],P[i:i+64])
    R=b.predict(M)
    trust=Trust(P[8191:12288],R[8192:12288])
    mask=np.concatenate([rng.permutation(16)<8 for _ in range(12)])
    log=[];examples=[]
    for j,late in enumerate(mask):
        start=12288+j*64;sl=slice(start,start+64);phase=j//64
        h=trust.predict(R[sl]);alpha=trust.weight()
        z=np.concatenate([h,h[:,[1 if phase==1 else 2]],P[sl,None]],axis=1)
        if not late:z[:]=P[sl,None]
        inputs=np.concatenate([np.broadcast_to(a[sl,None,None],(64,6,1)),a[sl,None,None]*z],axis=2)
        pred=inputs@w
        log.append(np.column_stack([t[sl],pred,np.full(64,late),np.full(64,alpha),a[sl],P[sl],R[sl]]))
        if late and j in [int(np.flatnonzero(mask[k:k+16])[0])+k for k in range(0,192,16)]:
            i=int(np.argmax((pred[:,0]-t[sl])**2));q=start+i
            def bank(C,D,L,n):
                m,p,f=L[192+j]
                return dict(x=C[:,q*n],y=D[:,q*n],local=f[i,:,0],z=m[i],upper=p[i])
            examples.append(dict(t=q,probe=bank(x,y,H,8),motion=bank(u,v,G,1),codes=[M[q],P[q],R[q]],inputs=inputs[i],pred=pred[i],target=t[q],previous=trust.last,age=i+1,alpha=alpha))
        trust.update(R[sl],P[sl])
    log=np.vstack(log)
    late=log[log[:,7]==1].reshape(3,2048,-1)
    s=((late[:,:,1:7]-late[:,:,:1])**2).mean(1)
    weights=late[:,:,8].mean(1)
    def coupled(i):return bool(np.all(s[[0,2],i]<=.8*s[[0,2],1]))
    gates=[coupled(0),s[1,0]<=1.15*s[1,1]+.01,s[1,0]<=.85*s[1,2],np.all(s[:,0]<=1.3*s[:,4]+.01)]
    return dict(seed=seed,examples=examples,log=log,score=s,weights=weights,decay=trust.decay,fixed=trust.fixed,w=w,bridge=b.unit.w,gates=gates,passes=bool(all(gates)),viable=bool(coupled(4) and s[1,4]<=.85*s[1,2]),adjust=bool(weights[1]<min(weights[0],weights[2])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40100,40120)],default=lambda x:x.tolist(),allow_nan=False))
