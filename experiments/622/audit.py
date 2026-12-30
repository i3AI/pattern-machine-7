from run import *
from copy import deepcopy
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
def test_routes(mode):
    z,p,m,_=data(0,True)
    z=np.concatenate((z[:260],z[2688:2948],z[19072:19332]))
    u=Context(z[0],mode)
    G=np.broadcast_to(np.eye(8),(8,2,6,8,8)).copy();H=np.zeros_like(G)
    risk=np.zeros((8,2,6));center=np.zeros((8,2,8));count=np.zeros((8,2));sm=z[0]
    sites=np.arange(8)
    for t,x in enumerate(z[:-1]):
        y=z[t+1]
        if mode==2:
            sm=.95*sm+.05*x
            use=np.zeros(8,int)
            for i in sites:
                j=t if t<2 else np.argmin([np.linalg.norm(vec-sm[i]) for vec in center[i]])
                use[i]=j
                count[i,j]+=1;center[i,j]+=(sm[i]-center[i,j])/count[i,j]
            route=use[:,None].repeat(6,1)
        else:route=risk.argmin(1)
        options=(x[:,None,None,None]@np.linalg.solve(G,H)).squeeze(3)
        if t in (0,127,128,260,520):
            yy=y.copy();yy[m[t,4:]]+=100
            alt=deepcopy(u).issue(t,x,yy,p,m[t])
        out,a=u.issue(t,x,y,p,m[t]);eq(a,route)
        if t in (0,127,128,260,520):
            eq(alt[1],a)
            for l,r in zip(out,alt[0]):eq(l,r)
        actual=out[1][sites[:,None],np.argsort(p)]
        eq(actual[:,:6],options[sites[:,None],route,np.arange(6)])
        err=((options-y[:,None,None])**2).sum(-1)
        fallback=((actual[:,6:]-y[:,None])**2).sum(-1).min(1)
        if mode==0:risk=.95*risk+err.min(2)[:,:,None]
        if mode==1:risk=.95*risk+err
        for i in sites:
            if mode==2:
                b=route[i,0];j=err[i,b].argmin()
                keep=err[i,b,j]<=fallback[i]
            else:
                b,j=np.unravel_index(err[i].argmin(),(2,6));keep=err[i,b,j]<fallback[i]
            if keep:G[i,b,j]+=np.outer(x[i],x[i]);H[i,b,j]+=np.outer(x[i],y[i])
        eq(G,u.grams);eq(H,u.crosses)
def audit():
    for mode in range(3):test_routes(mode)
    raw=np.load(here/'scores.npy')
    old=np.load(here.parent/'620'/'scores.npy')
    eq(raw[:,3,:2],old[:,[0,3]])
    rows=json.loads((here/'results.json').read_text());assert len(rows)==24
    k0=0
    for l,r in enumerate(rows):
        k=l//2;s=l%2==1
        assert k==r['k'] and s==r['insert']
        z,p,m,g=data(k,s)
        if s:g=g+[np.where((np.arange(len(m))+1-2688)//4096==d)[0] for d in (0,1)];g[-2]=g[-2][1:]
        scores=raw[k0:k0+len(m)];k0+=len(m)
        cost=np.stack([scores[idx].mean(0) for idx in g],1)
        eq(r['cost'],cost);eq(r['win'],cost[:,:,0]<cost[:,:,1])
        assert np.all((scores[:,:,3]>=0)&(scores[:,:,3]<=1))
        for b,cases in enumerate(r['samples']):
            for ids,first,worst in zip(g,cases[::2],cases[1::2]):
                assert first['t']==ids[0] and worst['t']==ids[(scores[ids,b,0]-scores[ids,b,1]).argmax()]
                for a in first,worst:
                    t=a['t'];i=a['j'];v=m[t,:4];assert i in m[t,4:]
                    eq(a['v'],v);eq(a['seen'],z[t+1,v]);eq(a['target'],z[t+1,i]);eq(a['prev'],z[t])
                    pred=np.array(a['pred']);w=np.array(a['weights']);B=np.array(a['prob'])
                    eq(pred[3],B@np.array(a['opts']));eq(pred[0],pred[3]+w@(pred[1:3]-pred[3]))
                    eq(pred[4],pred[1:3].mean(0));eq(B.sum(),1)
                    if b!=1:assert len(set(a['route']))==1
    assert k0==len(raw)
    print('622 control, causal probes, routes, writes, summaries and examples verified')
if __name__=='__main__':audit()
