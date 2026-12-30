from run import *
from pm7.integrated.r462.recall import merge
R=load(471)
assert [r['seed'] for r in R]==list(range(43200,43220))
for r,v,z,t in zip(load(463),load(465),load(470),R):
    ch=prefix(r,v,z);a,d,D,perm=world(t['seed']);cut=sum(d[:13])
    assert np.array_equal(d,t['dur']) and np.array_equal(perm,t['perm'])
    old=np.array(z['level'])[:,2];assert np.allclose(old,t['old'])
    for b,c in enumerate(t['conditions']):
        s=np.array(c['signal']);p=np.array(c['pred']);order=perm if b else np.arange(8)
        assert np.array_equal(s[:cut+1],a[:cut+1]) and np.array_equal(s[cut+1:],a[cut+1:,order])
        assert np.array_equal(p[:,4],s[:-1])
        base=np.array(t['conditions'][0]['pred'])[:,0]
        assert np.array_equal(p[:cut,6],base[:cut]) and np.array_equal(p[cut:,6],base[cut:,order])
        for j in [0,1,2,3,5]:
            U=np.eye(8)*8;V=np.zeros_like(U);bank=list(ch.bank) if j!=3 else []
            anchor=None;buf=[];pending=[];events={i:(prob,save) for i,k,prob,save in c['events'] if k==j}
            for i,(x,y) in enumerate(zip(s,s[1:])):
                w=np.linalg.solve(U,V);maps=[m for _,m in bank]
                if j==2:maps=[]
                if j==3:maps=[np.zeros_like(w)]*(6-len(maps))+maps
                if j==5:maps=[D if i<cut else D[order][:,order]]
                H=np.stack([w,np.zeros_like(w),*[m if j==3 else w@m for m in maps]])
                out=x@H;pr=np.r_[51.,np.ones(len(H)-1)/(len(H)-1)]/52
                assert np.max(abs(pr@out-p[i,j]))<1e-6
                var=.04+np.r_[x@np.linalg.solve(U,x),x@x/8,np.repeat(.02*(x@x),len(maps))]
                log=np.log(pr)-4*np.log(var)-.5*((out-y)**2).sum(1)/var
                odds=np.exp(log-log.max());fresh=odds[1:].sum()/odds.sum()
                k=log.argmax()
                if k:U=np.eye(8)*(8 if k==1 else 50);V=U@H[k]
                U+=25*np.outer(x,x);V+=25*np.outer(x,y)
                if fresh>.5:anchor=w;pending=buf[-34:];buf=[]
                save=False
                if j in (0,3) and anchor is not None:
                    buf.append((x if j==3 else x@anchor,y))
                    if len(buf)==2 and len(pending)==34:
                        u,h=map(np.stack,zip(*pending[:32]))
                        stat=(u.T@u,u.T@h,32)
                        if len(bank)==6:merge(bank)
                        bank.append((stat,np.linalg.solve(stat[0]+.032*np.eye(8),stat[1])));save=True
                assert (i in events)==(save or fresh>.5)
                if i in events:assert events[i][1]==save and abs(events[i][0]-fresh)<1e-6
            if j==0:assert np.allclose([m for _,m in bank],c['bank'])
        maps=np.stack([np.zeros((8,8)),*c['bank']]);level=[]
        for q in z['probes']:
            u,h=np.array(q['u']),np.array(q['v']);errs=[]
            for k in range(3,9):
                idx=(((u[:,None,k-3:k-1]@maps)-u[:,None,k-2:k])**2).sum((2,3)).argmin(1)
                errs.append(((np.einsum('ni,nij->nj',u[:,k-1],maps[idx])-h[:,k])**2).mean())
            level.append(np.mean(errs))
        assert np.allclose(level,c['level'])
        loss=np.square(p-s[1:,None]).mean(2);starts=np.cumsum(d[:-1])
        early=np.stack([loss[i+1:i+8].mean(0) for i in starts])
        m=np.stack([early[4:8].mean(0),early[8:12].mean(0),early[12:].mean(0),loss[52:].mean(0),loss[starts].mean(0),early[12],loss[cut]])
        assert np.allclose(early,c['early']) and np.allclose(m,c['means'])
        ratio=m/m[:,1:5].min(1)[:,None]
        ok=[ratio[0,0]<=.8,ratio[2,0]<=.8,ratio[3,0]<=.95,m[1,0]<=1.2*m[1,2]+.01,*(level<=1.2*old+.01)]
        assert np.array_equal(ok,c['tests']) and all(ok)==c['passed'] and (ratio[[0,2],5]<=.8).all()==c['opportunity']
for b in range(2):
    rows=[t['conditions'][b] for t in R]
    m=np.array([q['means'] for q in rows])
    print(b,m.mean(0).round(4),m.std(0,ddof=1)[:,0].round(4),sum(q['passed'] for q in rows),sum(q['opportunity'] for q in rows))
    print([np.flatnonzero(~test).tolist() for test in np.array([q['tests'] for q in rows]).T])
    print('levels',np.mean([q['level'] for q in rows],0),np.mean([t['old'] for t in R],0))
