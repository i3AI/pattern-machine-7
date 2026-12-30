from banks import *
from pm7.routing_v1 import Map,Router
here=Path(__file__).resolve().parent

def route(P,M,source):
    router=Router(3);oracle=[Map(2,1) for _ in range(3)]
    rows=[];choices=[];details=[]
    for i in range(8192,len(P),64):
        sl=slice(i,i+64);x=M[sl];j=int(source[i])
        allp,pick,joint=router.predict(x)
        if i==12288:fixed=int(pick);w=router.maps[pick].w.copy()
        if i>=12288:
            rows.append(np.stack([allp[:,pick],joint,x[:,fixed]@w,x[:,j]@oracle[j].w,np.zeros_like(joint),P[sl]],1))
            choices.append([pick,j,fixed])
            details.append((allp,router.errors.copy(),router.joint.w.copy(),[m.w.copy() for m in router.maps],oracle[j].w.copy(),w))
        router.update(x,P[sl],allp)
        oracle[j].update(x[:,j],P[sl])
    return np.vstack(rows),np.array(choices),details

def run(seed):
    rng=np.random.default_rng([seed,403])
    worlds=[world(seed+100000*i) for i in range(3)]
    a,b,c=map(int,rng.permutation(3))
    source=np.full(24576,a);source[16384:20480]=b
    dial=np.where(source==a,worlds[a][2],worlds[b][2])
    cmd=rng.normal(size=len(dial));target=cmd*dial+rng.normal(0,.05,len(cmd))
    x,y=probes(rng,dial);P,H=encode(x,y,8)
    banks=[encode(f[:-1].transpose(1,0,2),f[1:].transpose(1,0,2),1) for f,*_ in worlds]
    M=np.stack([m for m,g in banks],1)
    tr=slice(4096,6144);te=slice(12288,None)
    w=fit(np.column_stack([cmd,cmd[:,None]*P])[tr],target[tr]);wb=fit(cmd[tr,None],target[tr])
    codes,choice,details=route(P,M,source)
    perm=np.array([2,0,1]);other,chosen,_=route(P,M[:,perm],np.argsort(perm)[source])
    assert np.allclose(codes,other,atol=1e-10,rtol=0) and np.array_equal(choice,perm[chosen])
    pred=cmd[te,None]*(w[0]+codes@w[1:]);pred[:,4]=cmd[te]*wb[0]
    loss=(pred-target[te,None])**2
    z=loss.reshape(3,64,64,6);s=z.mean((1,2));early=z[:,:8].mean((1,2));late=z[:,8:].mean((1,2))
    acc=(choice[:,0]==choice[:,1]).reshape(3,64)[:,8:].mean(1)
    def gate(i):return [np.all(s[:,i]<=.65*s[:,4]),s[1,i]<=.75*s[1,2],np.all(late[:,i]<=1.5*late[:,3]+.01)]
    def example(i):
        q=int(i+12288);h,k=divmod(q,64);idx=i//64
        allp,err,joint,maps,oracle,fixed=details[idx]
        def bank(C,D,L,n):
            m,p,f=L[h]
            return dict(x=C[:,q*n],y=D[:,q*n],local=f[k,:,0],z=m[k],upper=p[k])
        sensors=[bank(x,y,H,8)]
        for (f,*_),(_,G) in zip(worlds,banks):
            sensors.append(bank(f[:-1].transpose(1,0,2),f[1:].transpose(1,0,2),G,1))
        return dict(t=q,sensors=sensors,signals=M[q],allp=allp[k],errors=err,joint=joint,maps=maps,oracle=oracle,fixed=fixed,choice=choice[idx],cmd=cmd[q],codes=codes[i],pred=pred[i],target=target[q])
    return dict(seed=seed,examples=[example(i) for i in [0,4096,6144,8192,12287,int(loss[:,0].argmax())]],log=np.column_stack([target[te],pred]),w=w,wb=wb,choice=choice,score=s,early=early,late=late,accuracy=acc,gates=[gate(0),gate(1)],passes=bool(all(gate(0))),joint=bool(all(gate(1))),match=bool(min(acc)>=.75),viable=bool(np.all(s[:,3]<=.65*s[:,4])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40300,40320)],default=lambda x:x.tolist(),allow_nan=False))
