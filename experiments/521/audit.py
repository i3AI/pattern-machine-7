from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def solve(x,y):
    return np.linalg.lstsq(np.vstack([x,np.eye(x.shape[1])]),np.vstack([y,np.zeros((x.shape[1],x.shape[1]))]),rcond=None)[0]
rows=json.loads((here/'results.json').read_text())
for r in rows:
    k,n,d=r['seed'],r['n'],r['d']
    obs,known,rand,shift,masks,settings=world(k,n,d)
    assert len(set(settings[48:58]))==10 and not set(settings[:48])&set(settings[48:58])
    check(known,r['known']);check(rand,r['random']);check(known[known],np.arange(2*n))
    if d:check(abs(obs),1)
    for off,sec in zip((shift,0),r['sections']):
        x=obs[off:-1];y=obs[off+1:];ms=[m[off:] for m in masks]
        p,l,rec,W=predict(x,y,rand,known)
        for w,m,c,h in zip(masks,ms,sec['cost'],sec['hit']):
            check(y[m],obs[1:][w]);check(((p[m]-y[m,None])**2).mean((0,2)),c);check((l[m]==known).mean(),h)
        for t,(idx,peer,fast) in rec.items():
            assert idx.min()>=max(0,(t-8)//64-128) and (idx.max()+1)*64<=t-8
        for j in [0,len(W)//2,len(W)-1]:
            a=slice(j*64,(j+1)*64);check(solve(x[a],y[a]),W[j])
        for e in sec['samples']:
            i=e['i'];t=e['t'];q=(t-8)//64;start=max(0,q-128)
            bank=W[start:q]
            edge=(bank**2).sum(0);edge=edge+edge.T;np.fill_diagonal(edge,0)
            peer=np.argmax(edge,1);check(peer,e['link'])
            loss=((x[t-8:t]@bank-y[t-8:t])**2).sum(1)
            for method,b in enumerate([peer,None,'all',rand,known]):
                for col in range(2*n):
                    a=loss[:,col]
                    if method==2:a=loss.mean(1)
                    elif b is not None:a=a+loss[:,b[col]]
                    ids=np.array(e['slots'])[method,:,col]-start
                    check(a[ids],np.sort(a)[:4])
                    check(x[i]@bank[ids,:,col].mean(0),p[i,method,col])
            check(x[i]@solve(x[t-64:t],y[t-64:t]),p[i,5])
            check(e['out'],p[i]);check(e['target'],y[i]);check(e['x'],x[i]);check(e['history'],obs[off+t-8:off+t+1])
        if k==0 and off:
            i=np.flatnonzero(ms[1])[0];z=y.copy();z[i:]*=-1
            check(predict(x,z,rand,known)[0][:i+1],p[:i+1])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([521,2]).integers(0,16,(50000,16))
for j,b in enumerate(s):
    a=[r['sections'][j%2] for r in rows[j//2*16:j//2*16+16]]
    c=np.array([u['cost'] for u in a]);check(b['cost'],c.mean(0));check(b['hit'],np.mean([u['hit'] for u in a],0))
    for i,h in np.ndindex(5,6):
        v=c[:,i,h];d=100*(v-c[:,i,0])/v
        check(b['effects'][i][h],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified splits, clocks, fits, decisions, causal outputs, costs and intervals')
