from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
prev=runpy.run_path(str(here.parent/'191/run.py'));b=prev['b'];ids=prev['ids']
def reduce(T,m):
    H=np.eye(m.max()+1)[m]
    return np.stack([H.T@t@H for t in T.transpose(1,0,2)],1)
def choose(T,V):
    P=T/np.maximum(1,T.sum(-1,keepdims=True))
    maps=[prev['base']['identity'](P),b['unit'](P)[0]];scores=[]
    for m in maps:
        A=reduce(T,m);W=reduce(V,m);base=A.sum(0)+.5;base/=base.sum(1,keepdims=True)
        F=A+.5;F/=F.sum(-1,keepdims=True)
        gain=(W*np.log(F/base)).sum()/W.sum()
        effect=abs(F[:,0]-F[:,1]).sum(-1)@W.sum((1,2))/W.sum()/2
        scores.append(dict(n=len(A),gain=gain,effect=effect,passed=bool(1<len(A)<len(T) and gain>0 and effect>.01)))
    ix=max((i for i,t in enumerate(scores) if t['passed']),key=lambda i:scores[i]['n'],default=2)
    return (maps+[np.arange(len(T))])[ix],maps[1],dict(choice=ix,scores=scores)
def evaluate(T,V,true,phys,d,test,probe,support):
    one,par,s1=choose(T,V);up,_,s2=choose(reduce(T,one),reduce(V,one));two=up[one]
    def ok(m,x):return bool((m[test]==m[test[:,:1]]).all() and b['same'](m[test[:,0]],x))
    out=dict(selection=[s1,s2],correct=[ok(one,phys),ok(two,d)],models={})
    goal=np.column_stack([np.eye(4)[d],np.eye(12)[phys]]);v=goal
    for _ in range(6):opt=true@v;v=opt.max(1)
    out.update(optimal=opt[ids,:,:4],target=goal[ids,:4])
    forecasts={}
    for k,m in dict(raw=np.arange(len(T)),once=one,twice=two,parallel=par).items():
        A=reduce(T+V,m);n=len(A);P=A/np.maximum(A.sum(-1,keepdims=True),1)
        H=np.eye(n)[m];raw=np.stack([H.T@t for t in (T+V).transpose(1,0,2)],1)+.5
        forecasts[k]=(raw/raw.sum(-1,keepdims=True))[m]
        freq=H[test].mean(1);y=true@freq;w=freq.T/np.maximum(freq.sum(0)[:,None],1e-12)
        mean=np.einsum('ij,jab->iab',w,y)
        closure=(np.abs(y[:,None]-mean[None,:]).sum(-1).mean(-1)*freq).sum()/144
        L=H[probe];M=L[support];reward=L.T/np.maximum(1,L.sum(0)[:,None])
        rel=np.where(M.sum(0)[:,None]>0,M.T@goal[support*6,:4]/np.maximum(1,M.sum(0)[:,None]),.25)
        reward=np.column_stack([rel,reward]);val=reward;actual=goal
        for _ in range(6):
            q=P@val;val=q.max(1);pi=freq@q.argmax(1);r=true@actual
            actual=(1-pi)*r[:,0]+pi*r[:,1]
        reg=v-actual
        out['models'][k]=dict(n=n,closure=closure,relative=reg[:,:4].mean(),absolute=reg[:,4:].mean(),actions=12*n,codes=m[test[ids,0]],q=q[:,:,:4],reward=reward[:,:4])
    return out,forecasts
def run(seed):
    r=np.random.default_rng(seed);ev=np.random.default_rng(seed+100000);true,phys,states,d=prev['dynamics']()
    S=r.choice([-1.,1.],(72,80));z=r.integers(72)
    def advance(count):
        nonlocal z
        u=r.integers(2,size=count);e=r.random(count)<.2;alias=r.integers(6,size=count)
        j=int(z//24);x=int(z//6%4);seq=np.empty(count,int)
        for i,step in enumerate((1-2*(u^e)).tolist()):
            if 0<=x+step<4:x+=step;j=(j+1)%3
            seq[i]=j*24+x*6+alias[i]
        z=seq[-1];return u,S[seq]+r.normal(0,.25,(count,80))
    _,X=advance(4096);C=np.empty((128,80));n=0
    for x in X/np.linalg.norm(X,axis=1)[:,None]:
        if n<128 and (not n or (C[:n]@x).max()<.6):C[n]=x;n+=1
    def encode(X):return (X@C[:n].T).argmax(1)
    last=encode(X[-1:])[0];T=np.zeros((n,2,n),int);V=T.copy()
    support=np.concatenate([ev.choice(np.unique(phys[d==k]),2,replace=False) for k in range(4)])
    out=dict(seed=seed,states=[states[i] for i in ids],support=support,steps=[])
    forecasts=None
    for block in range(1,130):
        u,X=advance(4096);c=np.r_[last,encode(X)];last=c[-1]
        if forecasts is not None:
            for k,f in forecasts.items():
                step['models'][k].update(loss=-np.log(f[c[:-1],u,c[1:]]).mean(),example=[c[0],u[0],c[1],f[c[0],u[0]]])
            forecasts=None
        if block==129:break
        np.add.at(T if block%4 else V,(c[:-1],u,c[1:]),1)
        if block in [4,8,16,32,64,128]:
            X=np.repeat(S,64,axis=0)+ev.normal(0,.25,(72*64,80));test=encode(X).reshape(72,64)
            probe=encode(S[np.arange(12)*6+ev.integers(6,size=12)]+ev.normal(0,.25,(12,80)))
            step,forecasts=evaluate(T,V,true,phys,d,test,probe,support)
            step.update(inputs=X[ids*64],count=block*4096)
            out['steps'].append(step)
    out['models']=out['steps'][-1]['models'];return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(9400,9420)],default=lambda x:x.tolist(),allow_nan=False))
