from run import *
from pm7.integrated.r625.choice import Context,weights,proposals
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def check_blend():
    z,p,m,g=data(0,True)
    j,e,c=plan(0,len(m)//8)
    u=Context(z[0],0);G=np.zeros((3,8,2,2));H=np.zeros((3,8,2))
    for i,(goal,v,pick,b,cost,gain,ex) in enumerate(stream(z,p,m,j[:24],e,c)):
        trial=np.zeros_like(cost)
        for t in range(8*i,8*i+8):
            T=u.T;x=z[t];y=z[t+1]
            (pred,o,prob,_),_=u.issue(t,x,y,p,m[t])
            base=pred[3];err=y-base
            win=((y[:,None]-o)**2).sum(-1).argmin(1)
            tab=proposals(prob,o,T)
            for l in range(3):
                w=weights(G[l],H[l])
                if t==8*i:eq(w[goal],ex['weights'][l])
                G[l]*=.99;H[l]*=.99
                for s in v:
                    d=np.stack([tab[:,s,win[s]]-np.einsum('k,ikd->id',prob[s],tab[:,s]),(err[s]@u.W[s].reshape(8,64)).reshape(8,8)],1)
                    q=base+(w[:,:,None]*d).sum(1)
                    trial[l,:,np.where(v==s)[0][0]]+=((q[goal]-y[goal])**2).mean(-1)/8
                    if s==pick[l]:
                        for a in range(8):
                            if a!=s:G[l,a]+=d[a]@d[a].T;H[l,a]+=d[a]@err[a]
        eq(cost,trial)
def audit():
    check_blend()
    raw=np.load(here/'scores.npy')
    prior=np.load(here.parent/'624'/'prior.npy')
    rows=json.loads((here/'results.json').read_text());assert len(rows)==len(raw)==12
    for k,(r,L) in enumerate(zip(rows,raw)):
        z,p,m,g=data(k,True)
        goals,e,c=plan(k,len(L))
        train={tuple(j) for i,j in enumerate(goals) if i%4!=3}
        test={tuple(j) for j in goals[3::4]}
        assert len(train)==len(test)==28 and not train&test
        pair=np.zeros((8,8));source=np.zeros(8)
        for i,(j,a) in enumerate(zip(goals,L)):
            v=np.array(sorted(set(range(8))-set(j)))
            value=np.stack([pair[j].mean(0),source,np.zeros(8)])[:,v]
            eq(a[22:37].reshape(3,5),value)
            pick=v[value.argmax(1)];pick[2]=v[c[i]]
            if i%4!=3 and e[i]:pick[:]=pick[2]
            eq(pick,a[10:13]);eq(prior[k,i,j].mean(),a[3])
            gain=a[13:22].reshape(3,3)
            cost=a[37:].reshape(3,5)
            eq(cost[np.arange(3),np.searchsorted(v,pick)],a[:3])
            eq(cost.mean(1),a[4:7]);eq(cost.min(1),a[7:10]);eq(a[3]-gain.mean(1),a[:3])
            if i%4!=3:
                pair[j,pick[0]]=.8*pair[j,pick[0]]+.2*gain[0]
                source[pick[1]]=.8*source[pick[1]]+.2*gain[1].mean()
        groups=[np.unique(ids//8,return_counts=True) for ids in g[:5]+g[6:]]
        groups=[u[(cnt==8)&(u%4==3)] for u,cnt in groups]
        eq(r['count'],[len(h) for h in groups])
        eq(r['cost'],[L[h,:10].mean(0) for h in groups])
        eq(r['win'],np.array(r['cost'])[:,0]<np.array(r['cost'])[:,2])
        for l,(ids,first,worst) in enumerate(zip(groups,r['samples'][::2],r['samples'][1::2])):
            eq(r['use'][l],[np.bincount(L[ids,10+a].astype(int),minlength=8) for a in range(3)])
            assert first['i']==ids[0] and worst['i']==ids[(L[ids,0]-L[ids,3]).argmax()]
            for a in (first,worst):
                i=a['i'];j=goals[i];v=np.setdiff1d(np.arange(8),j)
                eq(j,a['targets']);eq(v,a['allowed']);eq(a['pick'],L[i,10:13])
                eq(z[8*i],a['x']);eq(z[8*i+1],a['y']);eq(L[i,:10],a['loss'])
                eq(a['base'],prior[k,i,j]);eq(np.mean(a['cost'],1),L[i,37:].reshape(3,5))
                eq(a['scores'],L[i,22:37].reshape(3,5))
                eq(np.array(a['prob'])@a['opts'],a['prior'][0])
                eq(np.array(a['forecast'])[:,0],a['prior'][0]+np.einsum('pi,sid->psd',np.array(a['weights'])[:,0],a['correction']))
    print('625 verified decisions, credits, selected-only updates, goals, scores and examples')
if __name__=='__main__':audit()
