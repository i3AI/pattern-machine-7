from banks import *
from pm7.relation_v1 import relation,average
here=Path(__file__).resolve().parent

def data(seed):
    rng=np.random.default_rng([seed,404])
    frames,_,dial,cmd,_=world(seed);n=len(cmd)
    sign=rng.choice([-1,1])*np.cumprod(np.where(rng.random(n)<.003,-1,1))
    d=sign*dial
    x,y=probes(rng,d)
    u,v=frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2)
    P,H=encode(x,y,8);M,G=encode(u,v,1)
    def sensors(q):
        h,k=divmod(q,64)
        def bank(C,D,L,n):
            m,p,f=L[h]
            return dict(x=C[:,q*n],y=D[:,q*n],local=f[k,:,0],z=m[k],upper=p[k])
        return [bank(x,y,H,8),bank(u,v,G,1)]
    return rng,cmd,sign,d,dial,P,M,sensors

def run(seed):
    rng,cmd,sign,d,dial,P,M,sensors=data(seed)
    a=cmd[:-32];target=a*sign[32:]+rng.normal(0,.05,len(a))
    tr=slice(8192,12256);te=slice(12288,None)
    third,raw,p=relation(M,P)
    late,_,l=relation(np.roll(M,512,axis=0)*((np.arange(len(M))>=512)[:,None]),P)
    known,_,k=relation(dial[:,None],d[:,None])
    products=average((M[:,:,None]*P[:,None,:]).reshape(len(P),4))
    v=rng.normal(size=(4,1));v/=np.linalg.norm(v)
    codes=[third,raw,products,products@v,average(np.column_stack([M,P])),late,known,np.empty((len(P),0))]
    weights=[];pred=[];inputs=[];scales=[]
    for z in codes:
        scale=np.maximum(1e-6,np.sqrt((z[tr]**2).mean(0)))
        X=np.column_stack([a,a[:,None]*(z[:-32]/scale)])
        w=fit(X[tr],target[tr])
        pred.append(X[te]@w);weights.append(w);inputs.append(X[te]);scales.append(scale)
    pred=np.column_stack(pred);loss=(pred-target[te,None])**2;s=loss.mean(0)
    def gates(i):return [s[i]<=.8*s[7],s[i]<=.85*s[4],s[i]<=.85*s[5],s[i]<=1.25*s[1]+.01]
    def example(i):
        q=int(12288+i)
        return dict(t=q,sensors=sensors(q),upper=[[M[q],p[q],P[q]],[M[q-512],l[q],P[q]],[[dial[q]],k[q],[d[q]]]],inputs=[v[i] for v in inputs],target=target[q],pred=pred[i],sign=sign[q],future=sign[q+32])
    return dict(seed=seed,score=s,gates=gates(0),passes=bool(all(gates(0))),product=bool(all(gates(2))),beats=bool(s[0]<=.9*min(s[2],s[3])),viable=bool(s[6]<=.8*s[7]),weights=weights,scales=scales,projection=v,examples=[example(i) for i in [0,512,len(pred)-1,loss[:,0].argmax(),int(np.flatnonzero(sign[12288:-32]!=sign[12320:])[0])]],log=np.column_stack([target[te],pred]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40400,40420)],default=lambda x:x.tolist(),allow_nan=False))
