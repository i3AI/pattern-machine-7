from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-9)
for key,v in estimate(rows).items():check(s[key],v)
for row in rows:
    a,y,truth,r,bases,q=inputs(row['seed'],row['d'])
    v=np.array(row['values'])
    check(np.concatenate([v[g].mean(0) for g in periods]),row['cost'])
    check(a,row['acts'])
    events=list(encode(a,y,r))
    for e in row['samples']:
        t=e['t']
        altered=y.copy();altered[t:,~m]+=50
        if t==192:
            prefix=list(encode(a[:t],altered[:t],r[:t]))
            check(prefix[-1][0],events[t-1][0])
        B,x=events[t-1];check(x,np.array(e['x']).reshape(3,-1))
        idx=a[:t]%8+8*(np.arange(t)//192)
        D=(y[:t]-.8*np.vstack([np.zeros(784),y[:t-1]]))*np.where(a[:t]<8,1,-1)[:,None]
        averages=np.stack([D[idx==i].mean(0) if i in idx else np.zeros(784) for i in range(16)])
        H=np.concatenate([B,[events[63][0][0]],bases,[subspace(averages)]])
        out=np.array(e['out']).reshape(9,-1)
        check(e['obs'],(altered[t]*m).reshape(28,28))
        check(e['q'],q[t].reshape(28,28));check(e['target'],truth[t].reshape(28,28))
        for j,h in enumerate(H):
            c=np.linalg.lstsq(np.vstack([h[:,m].T,np.sqrt(.05)*np.eye(4)]),np.r_[altered[t,m],np.zeros(4)],rcond=None)[0]
            check(c@h,out[j])
            if j<6:check(c,e['code'][j])
        check(out[7],np.kron(altered[t,m].reshape(14,14),np.ones((2,2))).ravel())
        diff=out[:,~m]-truth[t,~m]
        check([(diff**2).mean(1),(diff@q[t,~m])**2],v[t-64])
print('672 isolated code fits, causal history, masked examples, split and bootstrap checks OK')

