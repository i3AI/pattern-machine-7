import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.654.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];x,src,o,age=m.stream(k);H=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    t=np.arange(len(x));N=m.N
    v=np.zeros((len(x),2),bool)
    for l,idx in enumerate([t,t[src==k%2]]):
        z=x[idx];tr=r['trace'][l]
        v[idx[4:4+10*len(tr)].reshape(-1,10)[:,:8],l]=True
        for j,s in enumerate(r['samples']):
            if int(j>=8)!=l:continue
            i=s['t'];u=np.where(idx==i)[0][0]
            eq(z[u],s['y']);eq(s['q'][0],np.r_[1,z[u-4:u].flatten()])
            eq(s['q'][1],np.r_[1,z[u-2:u].flatten(),z[u+1:u+3].flatten()])
            eq(s['chosen'],tr[(u-4)//10]);eq(((np.array(s['pred'])-z[u])**2).mean(-1),H[i,l])
        if k>=2:continue
        for mode in range(2):
            state=np.zeros((7,2,21,21));last=np.full(6,-1);i=0;g=np.zeros(7);tmp=[]
            for n,rec in enumerate(tr):
                a=4+10*n;u=np.arange(a,a+8)
                Y=z[u]
                X=np.stack([np.column_stack([np.ones(8),z[u[:,None]+np.array(offset)].reshape(8,-1),Y]) for offset in [[-4,-3,-2,-1],[-2,-1,1,2]]])
                W=np.linalg.solve(state[:,:,:17,:17]+np.eye(17),state[:,:,:17,17:])
                e=((X[None,:,:,:17]@W-Y)**2).mean(-1)
                assert np.max(abs(e[i].T-H[idx[u],l,:,mode]))<1e-7
                g=np.maximum(g+e[i,0].sum()-e[:,0].sum(1),0)
                g[np.r_[last<0,n<8]]=0
                tmp.append(X.transpose(0,2,1)@X);state[i]+=tmp[-1];last[i]=n
                before=i;admit=False
                if mode==0 or (n+1)%8==0:
                    if max(g)>.8:
                        i=g.argmax()
                        if i==6:
                            i=min((j for j in range(6) if j!=before),key=lambda j:last[j])
                            state[i]=state[6];last[i]=n;admit=True
                        g[:]=0
                    if mode:g[:]=0
                if len(tmp)==8:
                    state[6]=sum(tmp);tmp=[];g[-1]=0
                assert rec[mode]==[before,i,int(admit)]
    ok=v[:,0]&(t%N>=1024)&(t%N<N-2)
    for j in range(8):
        mask=(src==j%2)&ok&[t>=0,t>=12288,age<64,age>=64][j//2]
        eq(H[mask,0].mean(0),r['cost'][j*2:j*2+2])
    eq(H[ok&v[:,1]&(t>=12288)].mean(0).reshape(4,6),r['cost'][16:])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([654,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

