from run import *
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
for n,r in enumerate(rows):
    k=n%24;x,d,v,rand=world(k,n//24)
    check(r['visits'],rows[k]['visits'])
    check(v,r['visits'])
    m=np.array([d[max(0,i-11):i+1].mean(0) for i in range(N)])
    y=np.stack([np.lib.stride_tricks.sliding_window_view(d[h:h+N+7],8,axis=0).mean(2) for h in (1,33)],1)
    send=np.zeros((N,8),bool)
    for i,ix in zip([0,1,2,3,4,5,7],r['sends']):
        assert len(set(ix))==1024
        send[ix,i]=True
    send[:,6]=True
    check(send[:,7],send[::-1,0]);check(send[:,5],rand)
    check(np.flatnonzero(send[:,4]),np.arange(0,N,16))
    pos=np.arange(N);index=np.maximum.accumulate(np.where(send,pos[:,None],-1),0)
    held=np.vstack([m,np.zeros(8)])[index]
    last=np.vstack([np.zeros((1,8)),held[:-1,0]])
    preds=[];sender=[];diff=[]
    for h,lag in enumerate([8,40]):
        out=[]
        for j in range(8):
            F=np.column_stack([np.ones(N),held[:,j]])
            upto=np.maximum(0,pos[::8]-lag+1)
            G=np.concatenate([np.eye(9)[None],np.cumsum(F[:,:,None]*F[:,None,:],0)+np.eye(9)])[upto]
            C=np.concatenate([np.zeros((1,9,8)),np.cumsum(F[:,:,None]*y[:,None,h],0)])[upto]
            W=np.linalg.solve(G,C)
            out.append((F.reshape(-1,8,9)@W).reshape(N,8))
            if j==6:
                base=(np.column_stack([np.ones(N),last]).reshape(-1,8,9)@W).reshape(N,8)
                diff.append(out[-1]-base)
                sender.append(out[-1])
        preds.append(np.stack(out,1))
    out=np.stack(preds,2)
    cost=((out-y[:,None])**2).mean(3)
    change=m-np.vstack([np.zeros((1,8)),held[:-1,1]])
    surprise=d[:N]-np.vstack([np.zeros((1,8)),m[:-1]])
    scores=np.stack([np.mean(np.square(diff),(0,2)),(change**2).mean(1),(surprise**2).mean(1),np.isin(pos,v+7)],1)
    left=1024-np.vstack([np.zeros((1,4)),send[:-1,:4].cumsum(0)])
    deltas=.12*(send[:,:4]-left/(N-pos[:,None]))
    log=np.empty((N,4));log[0]=np.log(.1)
    for i in range(1,N): log[i]=(log[i-1]+deltas[i-1]).clip(np.log(1e-7),np.log(10.))
    tests=scores>np.exp(log);tests[:,3]|=(scores[:,3]==0)&rand
    check(((left==N-pos[:,None])|tests)&(left>0),send[:,:4])
    halves=[slice(0,8192),slice(8192,N)][::1 if k%2==0 else -1]
    for i,h in enumerate(halves):
        check(cost[h][:2048].mean(0),r['early'][i]);check(cost[h][2048:].mean(0),r['late'][i]);check(send[h].sum(0),r['count'][i])
    check(cost.mean(0),r['all'])
    for e in r['samples']:
        i=e['t']
        for a,b in [('score',scores[i]),('cut',np.exp(log[i])),('sent',send[i]),('sender',np.array(sender)[:,i]),('x',x[i+1]),('prior',x[i]),('m',m[i]),('held',held[i]),('out',out[i]),('y',y[i]),('err',cost[i])]:check(b,e[a])
    if n%12==11:print(n,flush=True)
idx=np.random.default_rng([506,4]).integers(0,24,(50000,24))
z=json.loads((here/'estimates.json').read_text())
c=np.array([r['late'] for r in rows]).reshape(2,24,2,8,2)
check(c.mean(1),z['mean'])
v=c.mean((2,4))
for i in range(2):
    for j in range(8):
        a=100*(v[:,:,j]-v[:,:,i])/v[:,:,j]
        for h,q in enumerate([*a,a.mean(0)]):
            check([q.mean(),*np.percentile(q[idx].mean(1),[2.5,97.5]),(q>0).sum(),q.min(),q.argmin()],z['effects'][h][i][j])
print('verified schedules, quota, delayed fits, samples, costs and intervals')
