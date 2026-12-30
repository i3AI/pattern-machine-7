from banks import *
from pm7.lag_search_v1 import discover,compare,pooled
from copy import deepcopy
here=Path(__file__).resolve().parent

def run(seed):
    rng=np.random.default_rng([seed,408])
    frames,_,dial,cmd,_=world(seed);n=len(cmd)
    while True:
        a,b=sorted(map(int,rng.choice(np.arange(4,157),2,replace=False)))
        if b-a>=64:break
    sign=rng.choice([-1,1])*np.cumprod(np.where(rng.random(n)<.003,-1,1))
    u,v=frames[:-1].transpose(1,0,2),frames[1:].transpose(1,0,2)
    M,G=encode(u,v,1)
    def probe(d):
        x,y=probes(deepcopy(rng),d);P,H=encode(x,y,8)
        return x,y,P,H
    t=np.arange(n)
    single=discover(M,probe(dial[np.maximum(0,t-a)])[2])[0]
    null=discover(M,probe(world(seed+100000)[2])[2])[0]
    x,y,P,H=probe(dial[np.maximum(0,t-np.where(sign>0,a,b))])
    r,h,one,yp,z,ys,cost=discover(M,P)
    cal=slice(4096,8192)
    exact,correct,w=pooled(M,P,cal,(a,b));wrong,bad,ww=pooled(M,P,cal,(256,352))
    hs=np.column_stack([h*(r['width']==2),h,one,compare(correct,P)[0],compare(bad,P)[0]])
    tr=slice(12288,16352);te=slice(16384,None);c=cmd[:-32]
    target=c*sign[32:]+rng.normal(0,.05,len(c))
    weights=[];inputs=[];out=[]
    for i in range(6):
        X=np.column_stack([c,c*hs[:-32,i]]) if i<5 else c[:,None]
        coef=fit(X[tr],target[tr]);weights.append(coef);inputs.append(X[te]);out.append(X[te]@coef)
    pred=np.column_stack(out);loss=(pred-target[te,None])**2;s=loss.mean(0)
    actual=sign[16384:-32];chosen=hs[16384:-32];acc=(chosen==actual[:,None]).mean(0)
    def example(i):
        q=int(16384+i);j,k=divmod(q,64)
        def bank(C,D,L,n):
            m,p,f=L[j]
            return dict(x=C[:,q*n],y=D[:,q*n],local=f[k,:,0],z=m[k],upper=p[k])
        return dict(t=q,sensors=[bank(x,y,H,8),bank(u,v,G,1)],pairs=[[[M[q-r['first']]],[yp[q]]],[z[q],ys[q]],[exact[q],correct[q]],[wrong[q],bad[q]]],observed=P[q],cost=cost[q],inputs=[v[i] for v in inputs],target=target[q],pred=pred[i],sign=sign[q],future=sign[q+32],chosen=chosen[i])
    def works(i):return bool(acc[i]>=.75 and s[i]<=.8*s[5])
    gates=[r['width']==2,max(abs(np.array(r['delays'])-[a,b]))<=16,single['width']==1 and abs(single['first']-a)<=16,null['width']==0,works(0),s[0]<=.85*s[4]]
    return dict(seed=seed,truth=[a,b],cases=[r,single,null],accuracy=acc,score=s,weights=weights,extra=[w,ww],gates=gates,passes=bool(all(gates)),proposed=works(1),viable=works(3),examples=[example(i) for i in [0,512,len(pred)-1,loss[:,0].argmax()]],log=np.column_stack([target[te],pred,actual,chosen]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40800,40820)],default=lambda x:x.tolist(),allow_nan=False))
