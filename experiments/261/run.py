from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'233/run.py'))
P=list(base['base']['worlds']())[2][1]
def one(m):return np.eye(m.max()+1)[m]
def norm(x):return x/x.sum(-1,keepdims=True)
def solve(C,s,truth,y):
    B,R=base['estimate'](C);W=R.sum(1)
    F=B@np.linalg.matrix_power(B.mean(1),3)
    first=base['cluster'](abs(F[:,None]-F[None,:]).sum(-1).max(-1)/2)
    given=[np.unique(s&m,return_inverse=True)[1] for m in (3,7,14,28)]
    timed=[first];parallel=[first];D=(R@one(first)).reshape(64,-1)
    for i in range(3):
        if i:D=W@D
        for seq,X in [(timed,W@one(timed[-1]) if i else D),(parallel,D)]:
            seq.append(base['cluster'](abs(X[:,None]-X[None,:]).sum(-1)/2))
    cnt=C.sum((1,2));M={}
    for k,ms in [('timed',timed),('parallel',parallel),('fixed',[first]*4),('given',given),('raw',[]),('direct',[first])]:
        if k=='raw':q=F;stored=B.size
        elif k=='direct':
            H=one(first).T*cnt;v=norm(H)@F.reshape(64,-1)
            q=v[first].reshape(F.shape);stored=v.size
        else:
            U=[one(m) for m in ms]+[np.eye(64)]
            Q=np.stack([norm(U[0].T@C[:,a]@U[1]) for a in range(2)],axis=1)
            stored=Q.size
            for i in (1,2,3):
                T=norm(U[i].T@C.sum(1)@U[i+1]);Q=Q@T;stored+=T.size
            q=Q[ms[0]]
        assert np.allclose(q.sum(2),1)
        v=q@y;actual=truth@y;choices=v.argmax(1)
        loss=actual.max(1)-np.take_along_axis(actual,choices[:,None,:],axis=1)[:,0]
        same=[bool(np.array_equal(m[:,None]==m,g[:,None]==g)) for m,g in zip(ms,given)]
        M[k]=dict(sizes=[m.max()+1 for m in ms],same=same,stored=stored,maps=len(ms)*64 if k!='fixed' else 64,groups=ms,error=((q-truth)**2).sum(2).mean(),tv=abs(q-truth).sum(2).mean()/2,regret=loss.mean(),probs=q[:3],values=v[:3,:,0])
    return M
def run(i):
    rng=np.random.default_rng(i);s=rng.permutation(64);T=P[s][:,:,s];C,_=base['sample'](T,rng)
    truth=T@np.linalg.matrix_power(T.mean(1),3);y=rng.random((64,32))
    A=solve(T,s,truth,y);M=solve(C,s,truth,y)
    t=M['timed'];e=A['timed']
    near=lambda k:bool(M[k]['error']<=t['error']+.002 and M[k]['regret']<=t['regret']+.002)
    return dict(seed=i,models=M,exact={k:{v:m[v] for v in ['sizes','same','error','regret']} for k,m in A.items()},goal=y[:,0],target=truth[:3],values=(truth@y)[:3,:,0],s=s,pop=bool(all(e['same']) and e['error']<1e-10),passed=bool(all(t['same']) and t['error']<=.002 and t['regret']<=.002 and M['fixed']['error']>=t['error']+.02),parallel=near('parallel'),direct=near('direct'))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(16100,16120)],default=lambda x:x.tolist(),allow_nan=False))
