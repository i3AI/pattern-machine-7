import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.661.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];tapes,perm,c,A,G=m.stream(k);H=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    eq(c,r['cmd']);eq(perm,r['perm'])
    T=np.array(r['trace']);assert (T[64:,2]==T[64,2]).all()
    u=m.Unit();replay=[[],[]];allx=[];allf=[];alla=[];hits=[]
    for j,tape in enumerate(tapes):
        X,F,Y=m.block(tape,perm,c,A[j]);p=0
        for l,d in enumerate(A[j]):
            if l%31==0:
                eq(X[l,1:],tape[:,p:p+8].flatten()[perm]);eq(Y[l],tape[:,p+c])
            p+=c[d]
            if l%31==0:eq(F[l],tape[:,p:p+8].flatten()[perm])
        for t in range(0,len(X),64):
            q=slice(t,t+64);x=X[q];a=A[j,q];ids,raw,fs,heads=u.fit(j//2)
            eq(ids[:,1:]-1,T[32*j+t//64])
            pred=m.predict(x,fs,heads)
            if t in [0,1024,1984]:
                for d in range(3):
                    if allx:
                        Z=np.vstack(allx)[np.hstack(alla)==d];V=np.vstack(allf)[np.hstack(alla)==d]
                        eq(np.linalg.lstsq(np.vstack([Z,np.eye(17)]),np.vstack([V,np.zeros((17,16))]),rcond=None)[0],u.W[d])
                for b,rows in enumerate(replay):
                    if not rows:continue
                    z=np.array(rows)
                    for d in range(3):
                        v=z[z[:,17]==d]
                        for h,f in enumerate(fs):
                            L=v[:,:17]@f
                            ans=np.linalg.lstsq(np.vstack([L,np.eye(L.shape[1])]),np.r_[v[:,18],np.zeros(L.shape[1])],rcond=None)[0]
                            eq(x@f@ans,pred[:,h,b,d])
                if j>=2 and t>=1024:
                    hits.append(len(set(perm[raw[1:]-1])&set(np.r_[c,8+c])))
            err=np.square(pred-Y[q,None]).mean(3)
            actual=np.square(Y[q]-G[j,q,:,None])
            expected=np.square(pred-G[j,q,None,:,None])
            sel=np.concatenate([expected,expected.mean(2,keepdims=True)],2).argmin(3)
            value=np.concatenate([actual,actual.mean(1,keepdims=True)],1)
            regret=np.stack([value[np.arange(64)[:,None],b,sel[:,:,b]]-value[:,b].min(1)[:,None] for b in range(3)],1)
            eq(H[j,q,:2],err.transpose(0,2,1));eq(H[j,q,2],err.mean(2));eq(H[j,q,3:],regret)
            for s in r['samples'][2*j:2*j+2]:
                i=s['t']-t
                if 0<=i<64:
                    eq(s['x'],x[i]);eq(s['y'],Y[t+i]);eq(s['pred'],pred[i]);eq(s['choice'],sel[i]);eq(s['actual'],F[t+i]);eq(s['next'],x[i]@u.W)
                    for v,f in zip(s['msg'],fs):eq(v,x[i]@f)
            b=j//2;y=Y[q][np.arange(64),b,a]
            replay[b]=(replay[b]+np.column_stack([x,a,y]).tolist())[-512:]
            u.add(x,a,F[q],y,b);allx.append(x);allf.append(F[q]);alla.append(a)
    for i in range(4):
        j=(2 if i<2 else 0)+(i%2+k)%2
        eq(np.array(r['cost'])[6*i:6*i+6],H[j,1024:].mean(0))
    return k,hits
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([661,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

