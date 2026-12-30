from pathlib import Path
import sys,itertools,json,numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'367')]
from stream import flight,sound,panel
from pm7.branches_v1 import Common,bank,predict,merge,features,representation
from pm7.alternatives_v1 import late,regress
from pm7.recruit_v1 import Library

def run(seed):
    net=Common(seed);val={}
    f,ft,F=flight(seed)
    s,st,train,S=sound(seed+100000)
    b,bt,B=panel(seed+200000)
    for i in list(itertools.permutations(range(3)))[(seed-37400)%6]:
        for name,data in [f,s,b][i].items():
            n=len(data[0])*3//4
            net.update(name,*(x[:n] for x in data))
            val[name]=tuple(x[n:] for x in data)
    pairs,costs=merge(net,val);groups,U=bank(net,pairs[np.argmin(costs)])
    routes=[*itertools.combinations(range(4),1),*itertools.combinations(range(4),2)]
    def design(p,q,mode,u):
        return features(p,q,u) if mode==0 else late(p,q,u,'Compress')[0]
    P,Q,Y=train
    candidates=[]
    for m in range(2):
        for route in routes:
            u=representation(U,route)
            X=design(P,Q,m,u)
            candidates.append((((regress(X[:32],Y[:32],X[32:])-Y[32:])**2).sum(),m,u,X))
    _,m,u,X=min(candidates,key=lambda a:a[0])
    def forecast(d,p,q,u=u,X=X,Y=Y):
        out=[]
        for name in [('Near','Far'),('Sound','New'),('A','B')][d]:
            if name=='New':v=regress(X,Y,design(p,q,m,u))
            else:v=predict(net,name,U[next(i for i,g in enumerate(groups) if name in g)],p,q)
            out.append(v)
        return np.stack(out,1)
    from pm7.feedback_v1 import history,transfer
    rng=np.random.default_rng([seed,374])
    from pm7.correspondence_v1 import relative,local
    from pm7.common_v1 import Outcome,inputs
    from pm7.fusion_v1 import Fusion
    data=[];training=[]
    def rhythm(n):
        return .5+.48*np.sin(rng.uniform(0,2*np.pi)+np.arange(n)*2*np.pi/rng.uniform(44,72))
    def mix(y,w):
        return y[:,0]+w[:,None]*(y[:,1]-y[:,0])
    for j,(p,q,y) in enumerate([F,S,B]):
        assert len(np.unique(p,axis=0))==1536
        c=forecast(j,p,q)
        data.append((p,q,y,c))
        u=mix(y[:512],rhythm(512))
        h,s=history(c[:512],u)
        d=c[40:512,1]-c[40:512,0];r=u[40:]-c[40:512,0]
        training.append((h,s,np.pad(d,((0,0),(0,2-d.shape[1]))),np.pad(r,((0,0),(0,2-r.shape[1])))))
    scores=[];examples=[];logs=[]
    for j in range(3):
        a,b=(j+1)%3,(j+2)%3
        common=.5+.48*np.sin(rng.uniform(0,2*np.pi,512))
        def practice(d):
            _,_,y,c=data[d]
            return relative(c[:512],mix(y[:512],common))
        model=Outcome()
        model.update(*inputs(practice(b)[:,None],np.empty((512,0))),practice(a)[:,None])
        slope,bias=model.W.reshape(9,5,9)[[0,-1],-1,-1]
        p,q,y,c=[z[512:] for z in data[j]]
        P,Q,Y,C=[z[512:] for z in data[a]]
        w=rhythm(1024);target=mix(y,w)
        h,s=history(c,target)
        prior=transfer([training[a],training[b]],h)[:,0]
        scores.append([]);examples.append([]);logs.append([])
        def obs(p,q,c,i):
            return dict(x=p[i].reshape(9,5)[:-1,-1],action=p[i,-5:-1],other=q[i,:-1],readers=c[i])
        for v in [w,1-w,.5+.48*np.sin(rng.uniform(0,2*np.pi,len(w)))]:
            source=mix(Y,v)
            x=relative(C,source)[40:]
            message=np.clip((1+slope*x+bias)/2,0,1)
            learned=local(x,s)
            values=[];weights=[]
            for z in [message,learned]:
                fuser=Fusion()
                k,l=zip(*(fuser.step(0,z[i],prior[i],c[i+40],target[i+40]) for i in range(len(z))))
                values.append(np.array(k)[:,0]);weights.append(l)
            u=np.column_stack([message,prior,values[0],values[1],learned,np.full(len(x),.5)])
            pred=c[40:,0,None]+u[:,:,None]*(c[40:,1,None]-c[40:,0,None])
            loss=((pred-target[40:,None])**2).sum(2)
            scores[-1].append(loss.mean(0))
            logs[-1].append(np.column_stack([x,s,*weights,loss]).round(9))
            examples[-1].append([dict(t=int(i+40),src=obs(P,Q,C,i+40),dst=obs(p,q,c,i+40),observed=source[i+40],history=h[i],message=x[i],weights=u[i],pred=pred[i],truth=target[i+40],loss=loss[i]) for i in [0,32,200,700,loss[:,3].argmax()]])
    v=np.array(scores)
    gates=np.column_stack([v[:,0,0]<=.8*v[:,0,5],v[:,0,2]<=.9*v[:,0,1],v[:,2,2]<=1.10*v[:,2,1]+.001,v[:,:2,3]<=.9*v[:,:2,1],v[:,2,3]<=1.10*v[:,2,1]+.001,v[:,:2,3]<=.9*v[:,:2,4]])
    return dict(seed=seed,score=scores,examples=examples,log=logs,gates=gates,zero=bool(gates[:,0].all()),pooled=bool(gates[:,1:3].all()),passes=bool(gates[:,3:6].all()),synergy=bool(gates[:,6:].all()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(37400,37420)],default=lambda x:x.tolist(),allow_nan=False))
