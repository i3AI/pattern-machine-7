from banks import *
from pm7.hierarchy_v1 import Unit
from pm7.channel_v1 import means
from pm7.address_v1 import private,Links
here=Path(__file__).resolve().parent
def run(seed):
    rng=np.random.default_rng([seed,421])
    a=world(seed)[2];x,y,b,_=probes(rng,a)
    c=rng.normal(size=(len(a),2));t=c*np.column_stack([a,b])+rng.normal(0,.05,c.shape)
    _,history=encode(x,y,8)
    z=np.vstack([v[0] for v in history]);p=np.vstack([v[1] for v in history])
    g=(z[:,:4,None]*(z[:,None,4:]-p[:,None,:])).reshape(len(a),16)
    mu,basis=private(g,4096)
    raw=means(g,8,np.arange(7,len(a)))-mu
    raw=np.vstack([np.zeros((7,16)),raw]);h=raw@basis
    links=Links();shuf=Links()
    early=slice(8192,10240);late=slice(14336,None)
    def design(j,m):
        return np.column_stack([c[:,j],c[:,j,None]*m])
    weights=[];demos=[]
    for j,start in enumerate([4096,10240]):
        u=slice(start,start+2048);tr=slice(start+2048,start+4096)
        fb=c[u,j]*t[u,j]
        links.register(j,h[u],fb)
        shuf.register(j,h[u],rng.permutation(fb))
        own=links.send(j,h)
        maps=[own,h[:,:1],links.send(0,h),own,shuf.send(j,h),h,raw,h[:,:0]]
        weights.append([fit(design(j,m)[tr],t[tr,j]) for m in maps])
        demos.append(dict(t=start,h=h[start],command=c[start,j],outcome=t[start,j],feedback=fb[0],direction=links.routes[j]))
        if j==0:
            before=design(0,own)[late]@weights[0][0]
            first=np.column_stack([design(0,m)[early]@w for m,w in zip(maps,weights[0])])
    pred=[];inputs=[]
    for j in range(2):
        maps=[links.send(j,h),h[:,:1],links.send(0,h),links.send(1,h),shuf.send(j,h),h,raw,h[:,:0]]
        rows=[design(j,m)[late] for m in maps]
        inputs.append(rows);pred.append(np.column_stack([m@w for m,w in zip(rows,weights[j])]))
    pred=np.stack(pred,2);err=(pred-t[late,None])**2
    s=err.mean(0);old=((first-t[early,0,None])**2).mean(0)
    delta=np.max(abs(before-pred[:,0,0]))
    gain=(s[7]-s)/(s[7]-s[6])
    gates=np.all(gain>=.8,1)&(s[:,0]<=1.25*old+.02)
    def example(i):
        q=int(14336+i);f=history[q//64][2][q%64,:,0]
        return dict(t=q,x=x[:,8*q],y=y[:,8*q],local=f,z=z[q],upper=p[q],private=h[q],inputs=[[v[i] for v in row] for row in inputs],pred=pred[i],target=t[q])
    return dict(seed=seed,demo=demos,weights=weights,score=s,early=old,gain=gain,gates=gates,delta=delta,passes=bool(gates[0] and delta<=1e-10),viable=bool(np.all(s[6]<=.7*s[7])),beats=bool(s[0].sum()<=.8*min(s[1].sum(),s[2].sum())),examples=[example(i) for i in [0,512,2047,err[:,0].sum(1).argmax()]],log=np.column_stack([t[late],pred.reshape(2048,16)]),prior=np.column_stack([t[early,0],first]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(42100,42120)],default=lambda x:x.tolist(),allow_nan=False))
