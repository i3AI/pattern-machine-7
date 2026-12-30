import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.660.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
from pm7.integrated.r656.link import tags
def check(r):
    k=r['k'];x,c,R,G=m.stream(k);H=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    A=np.array(r['trace']).reshape(4,1920,5);answers=[]
    live=m.Actor(0);edges=np.zeros((4,2,2,3));training=[];S=np.zeros((2,25,50))
    def message(x,i):return np.outer(np.r_[1,tags[i]],np.r_[1,x]).ravel()
    for j,X in enumerate(x):
        cmd=np.tile(c,(1920,1));c=np.roll(c,1);cmd[960:]=c
        step=np.take_along_axis(cmd,A[j],1)
        pos=np.cumsum(step,0)-step;after=pos+step
        eq(A[j,:960],np.tile(R[j,:960,None],(1,5)));eq(A[j,1600:],np.tile(R[j,1600:,None],(1,5)));eq(A[j,:,4],R[j])
        y=X[pos[:,:,None,None]+cmd[:,None,:,None]+np.arange(4)]
        cost=((y[:,:,:,:,2]-G[j,:,None,None,:])**2).mean(-1)
        paid=np.take_along_axis(cost,A[j,:,:,None],2)[:,:,0]
        eq(H[j,:,1],paid[960:1600]);eq(H[j,:,0],(paid-cost.min(2))[960:1600])
        for s in r['samples'][4*j:4*j+4]:
            t=s['t'];eq(s['goal'],G[j,t]);eq(s['cmd'],cmd[t]);eq(s['pos'],pos[t]);eq(s['x'],X[pos[t,:,None]+np.arange(4),0])
            eq(s['target'],y[t,:,:,:,2]);eq(A[j,t,:4],((np.array(s['pred'])-G[j,t])**2).mean(-1).argmin(1))
            answers.append(y[t,:,:,:,:2].tolist())
        # Reenact using a restricted observation stream. Independent ridge solutions authorize every live choice.
        live.seen.fill(0)
        for t in range(1920):
            e=-1 if 960<=t<1600 else t//80%2
            if t%10==0:live.fit()
            seen=[0] if e<0 else [e,e+1]
            obs={d:X[after[t,0]:after[t,0]+4,d] for d in seen}
            a=X[pos[t,0]:pos[t,0]+4,0] if 0 in seen else None
            if e<0:
                if t%10==0:
                    W=np.linalg.solve(S[:,:,:25]+np.eye(25),S[:,:,25:]);W[:,:,0]=0;W[:,0,0]=1
                    F=np.zeros((3,5,4))
                    for h in range(3):
                        subset=[(v,z) for b,v,z in training if b==h]
                        if subset:
                            u,z=map(np.stack,zip(*subset));F[h]=np.linalg.solve(u.T@u+np.eye(5),u.T@z)
                q=np.r_[1,a]@F
                pred=np.stack([message(v,live.sensors[0].m.i) for v in q])@W[0]@W[1][:,1:5]
                eq(A[j,t,0],((pred-G[j,t])**2).sum(1).argmin())
            else:
                u,v=[message(obs[d],live.sensors[d].m.i) for d in seen]
                S[e]+=np.outer(u,np.r_[u,v])
            if 0 in seen:
                training.append((A[j,t,0],np.r_[1,a],obs[0]));training=training[-192:]
            out=live.learn(t,a,A[j,t,0],obs,e)
            if e>=0:edges[j,int(t>=1600),e]+=out
    eq(edges,r['edges'])
    for i,row in enumerate(r['cost']):
        v=[j for j in range(4) if (j+k)%2==i%2 and (i%6<4 or j>=2)]
        u,z=(0,96) if i%6 in (2,3) else (96,640)
        eq(H[v,u:z,i//6].reshape(-1,5).mean(0),row)
    return answers
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:answers=list(pool.map(check,rows))
    (m.here/'targets.json').write_text(json.dumps(answers));print('verified',len(answers))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([660,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

