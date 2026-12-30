from banks import *
from pm7.relation_v1 import relation,average
here=Path(__file__).resolve().parent

from pm7.history_v1 import taps,products

def data(seed,timing):
    rng=np.random.default_rng([seed,406])
    frames,_,dial,cmd,_=world(seed);n=len(cmd)
    sign=rng.choice([-1,1])*np.cumprod(np.where(rng.random(n)<.003,-1,1))
    d=dial[np.maximum(0,np.arange(n)-np.where(sign>0,16,112))] if timing else sign*dial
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

def evaluate(seed,timing):
    rng,cmd,sign,d,dial,P,M,sensors=data(seed,timing)
    a=cmd[:-32];target=a*sign[32:]+rng.normal(0,.05,len(a))
    tr=slice(8192,12256);te=slice(12288,None)
    T=taps(M);history,_,p=relation(T,P);instant,_,f=relation(M,P)
    codes=[history,instant,products(T,P),products(taps(M,(0,16,112)),P),products(taps(dial[:,None],(0,16,112)),d[:,None]),np.empty((len(P),0))]
    weights=[];pred=[];inputs=[];scales=[]
    for z in codes:
        scale=np.maximum(1e-6,np.sqrt((z[tr]**2).mean(0)))
        X=np.column_stack([a,a[:,None]*(z[:-32]/scale)])
        w=fit(X[tr],target[tr])
        pred.append(X[te]@w);weights.append(w);inputs.append(X[te]);scales.append(scale)
    pred=np.column_stack(pred);loss=(pred-target[te,None])**2;s=loss.mean(0)
    def example(i):
        q=int(12288+i)
        return dict(t=q,sensors=sensors(q),upper=[[T[q],p[q],P[q]],[M[q],f[q],P[q]]],inputs=[v[i] for v in inputs],target=target[q],pred=pred[i],sign=sign[q],future=sign[q+32])
    return dict(score=s,weights=weights,scales=scales,examples=[example(i) for i in [0,512,len(pred)-1,loss[:,0].argmax(),int(np.flatnonzero(sign[12288:-32]!=sign[12320:])[0])]],log=np.column_stack([target[te],pred]))
def run(seed):
    rows=[evaluate(seed,j) for j in [False,True]]
    s=np.array([r['score'] for r in rows])
    gates=[*(s[:,0]<=.8*s[:,5]),*(s[:,0]<=1.25*s[:,2]+.01),s[1,0]<=.85*s[1,1]]
    return dict(seed=seed,rows=rows,gates=gates,passes=bool(all(gates)),retains=bool(s[0,0]<=1.15*s[0,1]+.01),viable=bool(np.all(s[:,4]<=.8*s[:,5])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40600,40620)],default=lambda x:x.tolist(),allow_nan=False))
