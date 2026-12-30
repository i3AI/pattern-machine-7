import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.652.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
def check(rows):
    X=m.source();N=6144;
    H=np.load(m.here/'scores.npy');S=np.load(m.here/'weights.npy')
    assert np.isfinite(H).all()
    y=np.arange(2,4*N,3)
    for k,r in enumerate(rows):
        eq(X[:N,k],X[:N,k+12]);eq(X[2*N:3*N,k],X[N:2*N,k+12])
        v=np.stack([H[(y//N==j)&(y%N>=768)&(y%N<=N-9),:,:, :].mean(0) for j in range(4)])
        a,b,c,d=v[[k%2,1-k%2,k%2+2,3-k%2],:,k]
        eq(r['cost'],np.vstack([(a+c)/2,(b+d)/2,c,d,v[2,:,k],v[1,:,k+12],a,b]))
        eq(r['win'],np.array(r['cost'])[:,0]<np.array(r['cost'])[:,1])
        for j,s in enumerate(r['samples']):
            t=s['t'];b=k+12*(j>=8);eq(s['x'][1:],X[t-3:t+1,b].flatten())
            eq(s['target'],X[[t+1,t+8],b]);a=np.array(s['weights'])
            eq(s['pred'],np.sum(np.array(s['parts'])*a[...,None],2))
            eq(H[t//3,:,b],((np.array(s['pred'])-np.array(s['target'])[:,None])**2).mean(2))
            eq(a[:,:3],S[t//3,:,b])
            for u in s['upper']:eq(np.sum(np.array(u['parts'])*np.array(u['weights'])[...,None],1),u['forecast'])
    r=np.random.default_rng(652);C=[m.Circuit(r),m.Circuit(r)]
    x=m.features((24,));blocks=[[],[]]
    # Rebuild weighted normal equations for first stream, both horizons.
    G=np.tile(np.eye(17),(2,6,4,1,1));B=np.stack([c.base.W[:,0] for c in C])
    for t,v in enumerate(X):
        m.hist(x,v)
        for i,c in enumerate(C):
            if t not in c.pending:continue
            f,p,a=[b[:,0] for b in c.pending[t]]
            e=((v[0]-p)**2).sum(-1)
            w=a*np.exp(-4*(e-e.min(1,keepdims=True)))
            w/=w.sum(1,keepdims=True)
            G[i]+=np.einsum('ij,il,im->ijlm',w,f,f)
            B[i]+=np.einsum('ij,il,m->ijlm',w,f,v[0])
            c.observe(t,v)
            if c.count%8==0:blocks[i].append(c.slow[...,13:].copy())
            if c.count in (1,32,2048,4096,8000):
                eq(np.linalg.solve(G[i],B[i]),c.base.W[:,0])
        if t%3==2:
            src=(np.arange(24)%2+(np.arange(24)<12)*(t//N))%2
            for i,c in enumerate(C):
                rec=c.issue(t,[1,8][i],x,src)
                if t<4*N-8:
                    eq(((m.mix(rec)-X[t+[1,8][i]])**2).mean(-1).T,H[t//3,i])
    truth=[]
    for k,r in enumerate(rows):
        both=[]
        for j,s in enumerate(r['samples']):
            targets=[]
            for i,u in enumerate(s['upper']):
                b=u['block'];v=k+12*(j>=8)
                eq(np.concatenate([z[:,v] for z in blocks[i][b-4:b]],1),np.array(u['x'])[:,1:])
                targets.append(blocks[i][b][:,v].tolist() if b<len(blocks[i]) else None)
            both.append(targets)
        truth.append(both)
    (m.here/'targets.json').write_text(json.dumps(truth))
    print('paired inputs, weighted solves, causal outputs and upper targets verified')
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    check(rows)
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([652,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

