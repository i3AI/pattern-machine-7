from banks import *
from copy import deepcopy
from pm7.lag_search_v1 import discover
from pm7.routing_v1 import Router
from pm7.challenge_v1 import challenge
here=Path(__file__).resolve().parent

def lag(M,P):
    r,h,one,yp,z,pair,cost=discover(M,P)
    i=np.arange(8192,16384)
    both=pair[i,np.argmin(cost[i-1],1)]
    single=r['scores'][1]<=r['scores'][2]
    q=i[0];j=12288
    return (yp[i] if single else both),dict(single=bool(single),lags=r['delays'],first=r['first'],w=r['maps'],x=M[j-r['first']],y=yp[j],z=z[j],pair=pair[j],err=cost[j-1],truth=P[j])

def route(M,P):
    net=Router(3);p=[]
    for i in range(4096,16384,64):
        x=M[i:i+64];out,k,joint=net.predict(x)
        if i==12288:
            demo=dict(x=x[0],y=out[0],w=[m.w.copy() for m in net.maps],err=net.errors.copy(),truth=P[i],joint=joint[0],jw=net.joint.w.copy())
        if i>=8192:p.append(out[:,k])
        net.update(x,P[i:i+64],out)
    return np.vstack(p),demo

def case(M,P,routing):
    va=P[8192:12288];te=P[12288:16384]
    scores=[];examples=[]
    for n in range(10):
        d=384*n
        x=np.roll(M,d,axis=0)
        if d:x[:d]=0
        pred,demo=(route if routing else lag)(x,P)
        examples.append(demo)
        scores.append(((pred-P[8192:16384])**2).reshape(2,4096,2).mean((1,2)))
        if not n:raw=pred
    scores=np.array(scores);zero=[np.mean(v*v) for v in [va,te]]
    absolute,passed=challenge(scores[:,0],zero[0])
    idx=np.arange(8192,16384)
    local=P[(idx//64)*64-1 if routing else idx-1]
    return dict(scores=scores,zero=zero,absolute=absolute,accepted=passed,examples=examples,log=np.column_stack([P[8192:16384],raw,local]))

def run(seed):
    rng=np.random.default_rng([seed,409])
    worlds=[world(seed+i*100000) for i in range(4)]
    a,b,c=map(int,rng.permutation(3));n=24576;t=np.arange(n)
    while True:
        d,e=sorted(map(int,rng.choice(np.arange(4,157),2,replace=False)))
        if e-d>=64:break
    sign=rng.choice([-1,1])*np.cumprod(np.where(rng.random(n)<.003,-1,1))
    da,db=worlds[a][2],worlds[b][2]
    banks=[encode(f[:-1].transpose(1,0,2),f[1:].transpose(1,0,2),1) for f,*_ in worlds[:3]]
    M=np.stack([v[0] for v in banks],1)
    def sensor(C,D,L,n):
        m,p,f=L[192]
        return dict(x=C[:,12288*n],y=D[:,12288*n],local=f[0,:,0],z=m[0],upper=p[0])
    sensors=[sensor(f[:-1].transpose(1,0,2),f[1:].transpose(1,0,2),G,1) for (f,*_),(_,G) in zip(worlds,banks)]
    def make(dial):
        x,y=probes(deepcopy(rng),dial);P,H=encode(x,y,8)
        sensors.append(sensor(x,y,H,8));return P[:16384]
    lagged=make(da[np.maximum(0,t-np.where(sign>0,d,e))])
    routed=make(np.where((t>=10240)&(t<14336),db,da))
    null=make(worlds[3][2])
    rows=[case(M[:16384,a],v,False) for v in (lagged,null)]+[case(M[:16384],v,True) for v in (routed,null)]
    def gate(i):
        r=rows[i]
        return bool(r['accepted'] and not rows[i+1]['accepted'] and r['scores'][0,1]<=.95*r['zero'][1])
    return dict(seed=seed,rows=rows,sensors=sensors,banks=[a,b],lags=[d,e],timing=gate(0),routing=gate(2),passes=gate(0) and gate(2))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40900,40920)],default=lambda x:x.tolist(),allow_nan=False))
