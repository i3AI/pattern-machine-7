from run import *
from pm7.integrated.r462.recall import merge
R=prev.prev.load(470)
assert [z['seed'] for z in R]==list(range(43200,43220))
tot=[];nom=[];miss=[];extra=[];first=[];late=[]
for z,r,v in zip(R,prev.prev.load(463),prev.prev.load(465)):
    seed=z['seed'];ch,_=prev.prev.prefix(r,v);x,y,dur,paths=world(seed)
    assert np.array_equal(z['x'],x) and np.array_equal(z['y'],y) and np.array_equal(z['dur'],dur)
    P=np.array(z['pred']);flags=np.array(z['flags']);starts=np.cumsum(dur)[:-1]
    miss.append((~flags[starts]).sum(0));extra.append(flags.sum(0)-flags[starts].sum(0))
    counts=np.zeros((4,7),int);proposed=np.zeros(7,int)
    for j in range(7):
        a=prev.prev.Store(ch);anchor=None;buf=[];prior=[];U=np.eye(8)*8;V=np.zeros((8,8))
        events={h[0]:h for h in z['events'] if h[1]==j}
        for i,(q,t) in enumerate(zip(x,y)):
            w=np.linalg.solve(U,V);bank=np.stack(a.stored()) if j!=6 else np.empty((0,8,8))
            h=np.concatenate([w[None],np.zeros((1,8,8)),w@bank])
            prob=np.r_[51.,np.ones(len(h)-1)/(len(h)-1)]/52
            out=q@h
            assert np.max(abs(prob@out-P[i,j]))<1e-6
            var=.04+np.r_[q@np.linalg.solve(U,q),q@q/8,np.repeat(.02*(q@q),len(bank))]
            L=np.log(prob)-4*np.log(var)-.5*((out-t)**2).sum(1)/var
            p=np.exp(L-L.max());flag=p[1:].sum()>p[0]
            assert flag==flags[i,j]
            best=L.argmax()
            if best:
                U=np.eye(8)*(8 if best==1 else 50);V=U@h[best]
            U+=25*np.outer(q,q);V+=25*np.outer(q,t)
            if flag:
                prior=buf[-34:];buf=[];anchor=w
                if len(prior)==34:proposed[j]+=1
            accepted=False;event=False
            if anchor is not None:
                if j==4:accepted=event=a.add(q@anchor,t) is not None
                elif j<4:
                    buf.append((q@anchor,t))
                    if len(buf)==2 and len(prior)==34:
                        event=True
                        u,d=map(np.stack,zip(*prior[:-2]))
                        stat=(u.T@u,u.T@d,32)
                        m=np.linalg.solve(stat[0]+.032*np.eye(8),stat[1])
                        margins=[]
                        for g,target in (buf if j==0 else prior[-2:]):
                            margins.append(min(np.mean((g@b-target)**2) for b in [a.zero,*a.stored()])-np.mean((g@m-target)**2))
                        accepted=[min(margins)>=.01,min(margins)>=.01,True,proposed[j]%4==1][j]
                        assert np.allclose(events[i][4],margins) and events[i][2]==proposed[j]
                        if accepted:merge(a.bank);a.bank.append((stat,m))
            assert event==(i in events)
            if event:assert events[i][3]==accepted
            if accepted:counts[(np.searchsorted(starts,i,side='right')-1)//8,j]+=1
        if j!=6:assert np.allclose(a.stored(),z['banks'][j])
        for k,(u,t) in enumerate(paths):
            bank=np.array([a.zero,*a.stored()]) if j!=6 else a.zero[None]
            item=z['probes'][k];assert np.array_equal(u,item['u']) and np.array_equal(t,item['v'])
            for n in range(3,9):
                c=u[:,None,n-3:n-1]@bank
                idx=((c-u[:,None,n-2:n])**2).sum((2,3)).argmin(1)
                assert np.array_equal(idx,np.array(item['idx'][j])[:,n-3])
                out=np.einsum('bi,bij->bj',u[:,n-1],bank[idx])
                assert np.allclose(out,np.array(item['p'][j])[:,n-3])
            assert np.isclose(np.mean((np.array(item['p'][j])-t[:,3:])**2),z['level'][k][j])
    L=((P-y[:,None])**2).mean(2)
    for key,val in summarize(L,dur,np.array(z['level'])).items():assert np.allclose(z[key],val)
    first.append(L[starts]);late.append(np.stack([q[16:].mean(0) for q in np.split(L,starts)[1:]]))
    tot.append(counts);nom.append(proposed)
    print(seed,np.where(~np.array(z['tests'])[:,0])[0],np.where(z['passed'])[0],counts[:,0],flush=True)
for k in ['tests','passed']:print(k,np.sum([z[k] for z in R],0))
for k in ['means','level']:
    m=np.array([z[k] for z in R]);print(k,m.mean(0).round(4),m.std(0).round(4))
print('miss',np.sum(miss,0),'extra',np.sum(extra,0),'writes',np.sum(tot,0),'nom',np.sum(nom,0))
for a in (first,late):print(np.mean(a,(0,1)).round(4))
