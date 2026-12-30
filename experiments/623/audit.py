from run import *
from copy import deepcopy
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
def test(mode):
    z,p,m,_=src.data(0,True)
    z=np.concatenate((z[:260],z[2688:2948],z[19072:19332]))
    u=Feedback(z[0],mode)
    G=np.broadcast_to(np.eye(8),(8,2,6,8,8)).copy();H=np.zeros_like(G)
    risk=np.zeros((8,2));sites=np.arange(8)
    rng=np.random.default_rng(623);other=np.random.default_rng(623)
    for t,x in enumerate(z[:-1]):
        y=z[t+1];before=risk.argmin(1)
        options=(x[:,None,None,None]@np.linalg.solve(G,H)).squeeze(3)
        quota=t%9
        if t in (0,127,128,260,520):
            yy=y.copy();yy[m[t,4:]]+=100
            alt=deepcopy(u).learn(t,x,yy,p,m[t],deepcopy(rng),quota)
        out,a=u.learn(t,x,y,p,m[t],rng,quota)
        if t in (0,127,128,260,520):
            eq(alt[1][:,0],a[:,0])
            for l,r in zip(out,alt[0]):eq(l,r)
        actual=out[1][sites[:,None],np.argsort(p)]
        eq(actual[:,:6],options[sites,before])
        err=((options-y[:,None,None])**2).sum(-1)
        fallback=((actual[:,6:]-y[:,None])**2).sum(-1).min(1)
        risk=.95*risk+err.min(2);after=risk.argmin(1)
        ok=err.min((1,2))<fallback
        sample=other.choice(np.flatnonzero(ok),min(quota,int(ok.sum())),replace=False)
        for i in sites:
            b,j=np.unravel_index(err[i].argmin(),(2,6))
            keep=[ok[i] and after[i]==b,i in sample,ok[i]][mode]
            eq(a[i],[before[i],ok[i],keep,before[i]!=after[i],b,after[i],j])
            if keep:G[i,b,j]+=np.outer(x[i],x[i]);H[i,b,j]+=np.outer(x[i],y[i])
        eq(G,u.grams);eq(H,u.crosses)
def audit():
    for mode in range(3):test(mode)
    raw=np.load(here/'scores.npy')
    old=np.load(here.parent/'622'/'scores.npy')
    eq(raw[:,2,:4],old[:,0])
    eq(raw[:,2,4],raw[:,2,5])
    eq(raw[:,1,5],np.minimum(raw[:,1,4],raw[:,0,5]))
    assert np.all(raw[:,:,5]<=raw[:,:,4])
    rows=json.loads((here/'results.json').read_text());assert len(rows)==24
    k0=0
    for l,r in enumerate(rows):
        k=l//2;s=l%2==1
        assert k==r['k'] and s==r['insert']
        z,p,m,g=src.data(k,s)
        if s:g=g+[np.arange(2688,6783),np.arange(6783,10879)]
        scores=raw[k0:k0+len(m)];k0+=len(m)
        cost=np.stack([scores[idx].mean(0) for idx in g],1)
        eq(r['cost'],cost);eq(r['win'],cost[:,:,0]<cost[:,:,1]);eq(r['counts'],scores[:,:,4:6].sum(0)*8)
        assert np.all((scores[:,:,3:]>=0)&(scores[:,:,3:]<=1))
        for b,cases in enumerate(r['samples']):
            for ids,first,worst in zip(g,cases[::2],cases[1::2]):
                assert first['t']==ids[0] and worst['t']==ids[(scores[ids,b,0]-scores[ids,b,1]).argmax()]
                for a in first,worst:
                    t=a['t'];i=a['j'];v=m[t,:4];assert i in m[t,4:]
                    eq(a['v'],v);eq(a['seen'],z[t+1,v]);eq(a['target'],z[t+1,i]);eq(a['prev'],z[t])
                    pred=np.array(a['pred']);w=np.array(a['weights']);B=np.array(a['prob'])
                    eq(pred[3],B@np.array(a['opts']));eq(pred[0],pred[3]+w@(pred[1:3]-pred[3]))
                    eq(pred[4],pred[1:3].mean(0));eq(B.sum(),1)
                    pre,ok,used,changed,best,post,j=a['route']
                    assert changed==(pre!=post) and used<=ok
                    if b==0:assert used==(ok and post==best)
    assert k0==len(raw)
    print('623 causal timing, writes, quotas, scores and samples verified')
if __name__=='__main__':audit()
