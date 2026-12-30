import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.684.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];Y=m.streams(k);H=np.load(m.here/'scores.npy')[k]
    assert H.shape==(2,584,2,7)
    for d in range(2):
        train,y=Y[d];assert len(train)==34816 and len(y)==3264
        for i,B in enumerate((H[d,512:536],H[d,536:560],H[1-d,560:],H[d,536:540],H[1-d,256:288])):
            start=15*d+i*3
            eq(row['cost'][start:start+3],np.vstack([B.mean((0,1)),B.mean(0)]))
        Q=np.array(row['choices'])[d]
        eq(Q[:,2],.5);eq(Q[:,3],1);eq(Q[:256,5],1-d);eq(Q[256:512,5],d)
        eq(Q[512:560,5],1-d);eq(Q[560:,5],d)
        eq(H[d,:256,: ,3],np.load(m.here.parent/'682/scores.npy')[k,d,:256,:,0])
        for g,group in enumerate([*row['data'][d][:2],row['data'][1-d][2]]):
            last=Y[1-d][0] if g==1 else train
            mu=np.zeros(8)
            for v in last[-8192:]:mu=127/128*mu+v/128
            hist=[]
            for v in y:
                mu=127/128*mu+v/128;hist.append(mu)
            hist=np.stack(hist)
            idx=np.arange(3264).reshape(24,136)[:,:128]
            B=[H[d,512:536],H[d,536:560],H[1-d,560:]][g]
            for j,lag in enumerate((1,4)):eq(B[:,j,6],((hist[idx]-y[idx+lag])**2).mean((1,2)))
            for c in group:
                t=c['t']*136+c['j']
                eq(c['x'],np.vstack([last[-7:],y])[t:t+8].T)
                eq(c['target'],y[[t+1,t+4]].T)
                P=(np.array(c['msg'])[:,None,:,:,None]*c['W']).sum(3)+c['bias'];eq(c['pred'],P)
                eq((P*np.array(c['mix'])[:,:,None,None]).sum(1),c['p'][:6])
                eq(np.stack([hist[t]]*2,1),c['p'][6])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([684,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

