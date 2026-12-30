from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'132/run.py'))
group,pool,freq,split,center=[alg[k] for k in ('group','pool','freq','split','center')]
def patch(x):
    return np.stack([np.roll(x,1),x,np.roll(x,-1)],1)
def rule(q):
    a,b,c=q.T
    return a^(b&c)
raw=np.indices((16,16,16)).reshape(3,-1).T
def world(seed,interaction):
    r=np.random.default_rng(seed);z=r.permutation(np.arange(16)%4);T=np.stack([z//2,z%2]);T^=T[:,:1].copy()
    target=np.array([T[0],T[0] if interaction else T[1]])
    aliases=np.array([[np.where(t==b)[0] for b in range(2)] for t in target])
    field=r.integers(16,size=64);frames=[field];actions=[];records=[];live=[[],[]]
    D=np.zeros((2,3,16,16));F=np.zeros((2,4096,16))
    def maps():
        f=lambda d:split(np.concatenate([center(c) for c in d],1))
        learned=[f(d) for d in D];common=f(D.sum(0))
        return [dict(repeat=(learned[k],2),shared=(common,2),both=(2*learned[0]+learned[1],4),given=(T[0] if not k else 2*T[0]+T[1],2 if not k else 4),one=(T[k],2)) for k in [0,1]]
    def encode(q,c,n):return c[q]@[n*n,n,1]
    B=[{k:np.zeros((n**3,16)) for k,(_,n) in m.items()} for m in maps()]
    def truth(q,k):
        y=rule(T[k,q]) if not (k and interaction) else rule(T[0,q])^T[1,q[:,0]]^T[1,q[:,2]]
        return y,(.15+.7*(y[:,None]==target[k]))/8
    def predict(q,k,m):
        P={};inputs={};labels={}
        for key,(c,n) in m.items():
            C=B[k][key].copy()
            for a,y,act in records:
                mask=act==k;np.add.at(C,(encode(a[mask],c,n),y[mask]),1)
            assert C.sum()==F[k].sum()
            idx=encode(q,c,n);u=group(C);P[key]=pool(C,u)[idx];inputs[key]=idx;labels[key]=u
            if key=='repeat':P['counts']=freq(C)[idx]
        A=F[k,q@[256,16,1]].copy();A[A.sum(1)==0]=F[k].sum(0);P['direct']=freq(A)
        assert all(np.allclose(v.sum(1),1) for v in P.values())
        return P,inputs,labels
    for i in range(128):
        m=maps();q=patch(field);act=r.integers(2,size=64);actions.append(act);y=np.empty(64,int)
        for k in [0,1]:
            mask=act==k;v,dist=truth(q[mask],k);y[mask]=v
            pred,_,_=predict(q[mask],k,m[k])
            live[k].extend(np.stack([abs(p-dist).sum(1)/2 for p in pred.values()],1))
        nxt=aliases[act,y^(r.random(64)<.15),r.integers(8,size=64)]
        if len(records)==8:
            old,out,choices=records.pop(0)
            for k in [0,1]:
                keep=choices==k
                for key,(c,n) in m[k].items():np.add.at(B[k][key],(encode(old[keep],c,n),out[keep]),1)
        records.append((q,nxt,act))
        for k in [0,1]:
            mask=act==k
            for C,a in zip(D[k],q[mask].T):np.add.at(C,(a,nxt[mask]),1)
            np.add.at(F[k],(q[mask]@[256,16,1],nxt[mask]),1)
        field=nxt;frames.append(field)
    final=maps();result=dict(classes=T,frames=frames,actions=actions)
    for k in [0,1]:
        q=raw[F[k].sum(1)==0];_,dist=truth(q,k);P,idx,u=predict(q,k,final[k]);ix=r.choice(len(q),24,replace=False);g=final[k]['repeat'][0]
        result[str(k)]=dict(size=len(q),test=q[ix],code={key:c for key,(c,n) in final[k].items()},agreement=max((g==T[k]).mean(),(g!=T[k]).mean()),truth=dist[ix],outputs={key:v[ix] for key,v in P.items()},inputs={key:v[ix] for key,v in idx.items()},labels=u,tv={key:abs(v-dist).sum(1).mean()/2 for key,v in P.items()},live=dict(zip(P,np.mean(live[k],0))))
    return result
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,visible=world(i,False),interaction=world(i,True)) for i in range(4500,4520)],default=lambda a:a.tolist()))
