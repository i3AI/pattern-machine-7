from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def fit(x,y):
    return np.linalg.lstsq(np.vstack([x,np.eye(x.shape[1])]),np.vstack([y,np.zeros((x.shape[1],y.shape[1]))]),rcond=None)[0]
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,y=world(k)
    m,seen,lo,stack,raw,sent=network(x)
    altered=x[0].copy();altered[~seen]+=123
    check(m,network([altered,*x[1:]])[0])
    check(sent[:,4],np.vstack([np.zeros((64,8)),sent[:-64,0]]))
    check(sent[:,1],stack.reshape(-1,3,8).mean(1));check(sent[:,2],x[1][::16]);check(sent[:,5],0)
    check(raw,np.column_stack(x[1:])[::16]);check(stack,np.column_stack(lo)[::4])
    for v,h,step,out in [(x[i+1][::4],2,4,lo[i]) for i in range(3)]+[(stack,8,16,sent[:,0]),(raw,8,16,sent[:,3])]:
        X=np.column_stack([np.ones(len(v)),v]);t=np.arange(0,N,step)
        for i in [0,400//step,8192//step,25000//step,len(t)-1]:
            ix=(t+h<=t[i])&seen[t+h]
            check(X[i]@fit(X[ix],x[0][t[ix]+h]),out[i])
    for j in range(6):
        t=np.arange(N);v=np.column_stack([x[0][t//512*512+np.minimum(t%512,383)],np.repeat(sent[:,j],16,axis=0)])
        check(v,m[:,j]);X=np.column_stack([np.ones(N),v]);p=X@fit(X[8192:24576],y[8192:24576])
        for i in range(2):
            mask=(t>=24584)&(seen==i)
            check(((p-y)[mask]**2).reshape(-1,3,2).mean((0,2)),np.array(r['cost'])[i,j])
        for e in r['examples']:
            i=e['t'];q=e['clock'];assert q==i//16*16
            check(e['raw'],raw[q//16]);check(e['lower'],stack[q//16]);check(e['sent'],sent[q//16])
            check(e['lowTarget'],x[0][q+2]);check(e['upperTarget'],x[0][q+8])
            check(e['out'][j],p[i]);check(e['msg'][j],v[i]);check(e['target'],y[i])
c=np.array([r['cost'] for r in rows])
z=json.loads((here/'estimates.json').read_text());check(z['cost'],c.mean(0))
idx=np.random.default_rng([514,2]).integers(0,24,(50000,24))
for i,l,j,b in np.ndindex(2,3,6,6):
    v=c[:,i,b,l];d=100*(v-c[:,i,j,l])/v
    check(z['effects'][i][l][j][b],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified 24 networks and all observed outcomes, examples and intervals')

