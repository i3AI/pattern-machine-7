import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.655.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];x,src,o,age=m.stream(k);H=np.load(m.here/'scores.npy')[k]
    T=np.array(r['trace']);ts=T[:,0];v=(ts%6144>=1024)&(ts%6144<=6134)
    eq(ts,np.arange(484,len(x)-9,40))
    for i in range(8):
        cond=[v,ts>=12288,o[ts]!=o[ts-160],o[ts]==o[ts-160]][i//2]
        eq(H[v&cond&(src[ts]==i%2)].mean(0),r['cost'][i])
    for s in r['samples']:
        t=s['t'];a=list(ts).index(t);w=np.array(s['weights'])
        eq(s['idx'],T[a,2:11])
        q=np.stack([np.r_[1,x[j-2:j].flatten(),x[j+1:j+3].flatten()] for j in range(t,t+8)])
        eq(q,s['q']);eq(s['y'],x[t:t+8]);eq(s['pred'],q@w)
        d=((q@w-x[t:t+8])**2).mean((1,2));eq(s['target'],10*(d[T[a,1]]-d))
        eq(H[a],d[s['idx']])
    if k>=2:return k
    lo=m.start();hist=[];P=np.random.default_rng([655,99]).normal(0,.5,(6,4))
    state=np.zeros((3,8,17,23));ages=np.full((3,6),-1);g=np.zeros((3,7));idx=np.zeros(3,int)
    versions=np.zeros((3,7),int);epoch=np.zeros(3,int);pending={};recent=[]
    for n,t in enumerate(range(4,len(x)-9,10)):
        bank=lo['banks'][0];i=bank.i
        if t+160 in ts:
            j=(t+160-484)//40
            def enc(l):
                return np.stack([np.bincount(l[b:b+4],minlength=6)/4@P for b in range(0,16,4)]).flatten()
            z=np.stack([np.r_[1,enc(hist[-16:])],np.r_[1,x[t-160:t].reshape(4,40,4).mean(1).flatten()],np.r_[1,enc(hist[-32:-16])]])
            w=np.linalg.solve(state[:,:,:,:17]+np.eye(17),state[:,:,:,17:])
            pred=np.einsum('ij,ikjl->ikl',z,w)
            W=m.fit(bank.S[:,1]);ok=bank.age>=0;W[~ok]=W[i]
            score=np.stack([pred[0,idx[0]],np.zeros(6),pred[0,7],pred[1,idx[1]],pred[2,idx[2]],-((Q[1]@W-Y)**2).mean((1,2)),pred[1,7],pred[2,7]])
            picks=[max([i,*np.flatnonzero(ok)],key=lambda v:a[v]) for a in score]
            eq(T[j,1:10],[i,*picks]);eq(T[j,11:],idx)
            pending[t+160]=(j,z,pred,W,i,idx.copy(),versions.copy(),epoch.copy())
        hist.append(int(i))
        Q=np.stack([np.stack([np.r_[1,x[b+np.array(o1)].flatten()] for b in range(t,t+8)]) for o1 in [[-4,-3,-2,-1],[-2,-1,1,2]]])
        Y=x[t:t+8]
        m.batch(lo,Q,Y,[np.zeros(8,int)]*3,n)
        if t not in pending:continue
        j,z,pred,W,i,h,V,E=pending.pop(t)
        d=((Q[1]@W-Y)**2).mean((1,2));target=10*(d[i]-d)
        eq(H[j],d[T[j,2:11]]);eq(d.min(),H[j,-1])
        B=np.stack([np.outer(a,np.r_[a,target]) for a in z]);recent.append(B)
        for b in range(3):
            state[b,7]+=B[b];a=h[b]
            if V[b,a]==versions[b,a]:state[b,a]+=B[b]
            if E[b]==epoch[b]:
                loss=((pred[b,:7]-target)**2).mean(1)
                for q in range(7):
                    if V[b,q]==versions[b,q] and (j>=8 if q==6 else ages[b,q]>=0):
                        g[b,q]=max(0,g[b,q]+(loss[a]-loss[q]))
                ages[b,a]=j;win=g[b].argmax()
                if g[b,win]>.8:
                    if win==6:
                        win=min([q for q in range(6) if q!=a],key=lambda q:ages[b,q])
                        state[b,win]=state[b,6];ages[b,win]=j;versions[b,win]+=1
                    idx[b]=win;epoch[b]+=1;g[b]=0
        if len(recent)==8:
            state[:,6]=sum(recent);recent=[];versions[:,6]+=1;g[:,6]=0
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([655,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

