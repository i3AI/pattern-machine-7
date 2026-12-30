import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.685.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];Y=m.streams(k);H=np.load(m.here/'scores.npy')[k]
    assert H.shape==(2,552,2,7)
    for d in range(2):
        train,y=Y[d];assert len(train)==32640 and len(y)==3264
        for i,B in enumerate((H[d,480:504],H[d,504:528],H[1-d,528:],H[d,504:508],H[1-d,240:272])):
            start=15*d+i*3
            eq(row['cost'][start:start+3],np.vstack([B.mean((0,1)),B.mean(0)]))
        Q=np.array(row['choices'])[d]
        eq(Q[:,2],.5);eq(Q[:,3],1);eq(Q[:240,5],1-d);eq(Q[240:480,5],d)
        eq(Q[480:528,5],1-d);eq(Q[528:,5],d)
        for g,group in enumerate([*row['data'][d][:2],row['data'][1-d][2]]):
            last=Y[1-d][0] if g==1 else train
            mu=np.zeros(8)
            for v in last[-8192:]:mu=127/128*mu+v/128
            hist=[]
            for v in y:
                mu=127/128*mu+v/128;hist.append(mu)
            hist=np.stack(hist)
            idx=np.arange(3264).reshape(24,136)[:,:128]
            B=[H[d,480:504],H[d,504:528],H[1-d,528:]][g]
            for j,lag in enumerate((1,4)):eq(B[:,j,6],((hist[idx]-y[idx+lag])**2).mean((1,2)))
            for c in group:
                t=c['t']*136+c['j']
                eq(c['x'],np.vstack([last[-7:],y])[t:t+8].T)
                eq(c['target'],y[[t+1,t+4]].T)
                P=(np.array(c['msg'])[:,None,:,:,None]*c['W']).sum(3)+c['bias'];eq(c['pred'],P)
                eq((P*np.array(c['mix'])[:,:,None,None]).sum(1),c['p'][:6])
                eq(np.stack([hist[t]]*2,1),c['p'][6])
        def corr(block,h):
            n=min(128,136-h)
            a=block[:n];b=block[h:h+n]
            with np.errstate(invalid='ignore',divide='ignore'):
                v=np.diag(np.corrcoef(a.T,b.T)[:8,8:])
            return np.where(np.minimum(a.std(0),b.std(0))<1e-10,0,v)
        def features(blocks):
            return np.stack([np.r_[corr(v,1),corr(v,4),corr(v,14)] for v in blocks])
        X=[];T=[];C=[]
        for l,dom in enumerate([d,1-d]):
            f=features(Y[dom][0].reshape(-1,136,8)[-17:])
            X.extend(f[:-1,:16]);T.extend(f[1:,16:])
            C.extend(np.c_[Q[240*l+224:240*l+240][:,[0,4]],np.full(16,dom)])
        X,T,C=map(np.array,(X,T,C))
        W=np.linalg.lstsq(np.vstack([X-X.mean(0),np.eye(16)]),np.vstack([T-T.mean(0),np.zeros((16,8))]),rcond=None)[0]
        for l,dom in enumerate([d,1-d]):
            item=row['slow'][d][l];a=np.array(item['x']);p=np.array(item['p'])
            f=features(Y[dom][1].reshape(-1,136,8))
            eq(a[:,:16],f[:-1,:16]);eq(a[:,19:],f[:-1,16:])
            eq(a[:,16:18],Q[505+l*24:528+l*24][:,[0,4]]);eq(a[:,18],dom)
            eq(item['y'],f[1:,16:]);eq(item['loss'],((p-f[1:,None,16:])**2).mean((0,2)))
            eq(p[:,4],f[:-1,16:]);eq(p[:,5],T.mean(0)+(a[:,:16]-X.mean(0))@W)
            for i,v in enumerate(a):
                eq(p[i,2],T.mean(0))
                for j,h in enumerate([0,1,3]):
                    match=C[:,j]==v[j+16];eq(p[i,h],T[match].mean(0) if match.any() else T.mean(0))
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([685,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            b=a[:,i] if i<30 else np.array([[v['loss'] for t in r['slow'] for v in t] for r in rows]).mean(1)
            x=b[:,j]-b[:,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

