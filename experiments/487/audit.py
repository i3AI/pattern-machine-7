from run import *
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)
def count(x,y):
    return 1+np.stack([np.stack([(xv.astype(float).swapaxes(-1,-2)@yv.astype(float)) for yv in [y<0,y>=0]],-1) for xv in [x<0,x>=0]],-2)
def audit_group(z,v,r,x,y):
    def route(w):
        a,b,c=[np.array(t) for t in r['plane']]
        return (w@a[:-1]>a[-1]).astype(int)+2*np.where(w@a[:-1]>a[-1],w@c[:-1]>c[-1],w@b[:-1]>b[-1]).astype(int)
    g=route(z);i=route(v)
    for k,plane in enumerate(r['plane']):
        p=np.array(plane);q=z if k==0 else z[g%2==k-1]
        check(np.median(q@p[:-1]),p[-1])
        check(abs(np.linalg.svd(q-q.mean(0),full_matrices=False)[2][0]@p[:-1]),1.)
    C=np.stack([count(x[g==j],y[g==j]) for j in range(4)])
    check(C,r['counts']);check(np.bincount(g),r['sizes'])
    return C[i],g,i
def verify(data,r):
    h,f,x,y,H,F,X,Y=data
    p,g,ix=audit_group(f,F,r['details'][0],x,y)
    a,_,iy=audit_group(h,H,r['details'][1],x,y)
    pooled=count(x,y);check(pooled,r['pooled'])
    neighbors=[]
    for block in np.split(H,16):
        z=((h[None]-block[:,None])**2).sum(-1)
        neighbors.extend(z.argsort(1,kind='stable')[:,:64])
    local=count(x[neighbors],y[neighbors])
    tables=[p,a,np.tile(pooled,(512,1,1,1,1)),local]
    choices=[];est=[]
    for c in tables:
        mass=c.sum(4);rate=c[...,1]/mass
        delta=rate[...,1]-rate[...,0]
        u=c.astype(np.int64)
        num=(u[...,0,1]*u[...,1,:].sum(-1)-u[...,1,1]*u[...,0,:].sum(-1))**2
        den=mass.prod(-1).astype(np.int64)*mass.sum(-1).astype(np.int64)**2
        value=num/den
        act=value.argmax(1)
        est.append(np.where(X[:,:,None]>=0,rate[...,1],rate[...,0]))
        choices.append(act)
    rows=np.arange(512)[:,None];ch=np.arange(8)
    def smoothed(w):
        return np.stack([((w[g==k]>=0).sum(0)+1)/(np.isfinite(w[g==k]).sum(0)+2) for k in range(4)])[ix]
    m=smoothed(x)
    choices.extend([np.tile(ch,(512,1)),np.repeat((m*(1-m)).argmax(1)[:,None],8,axis=1),np.zeros((512,8),int)])
    predictions=[est[0][rows,k,ch] for k in choices]+[smoothed(y)]+[est[j][rows,choices[j],ch] for j in [1,2,3]]
    err=(est[0]-(Y[:,None]>=0))**2
    loss=[(v-(Y>=0))**2 for v in predictions]+[err.mean(1),err.min(1)]
    check(np.stack([v.reshape(4,128,8).mean(1) for v in loss],1),r['loss'])
    for e in r['samples']:
        j=e['i']//4
        check(e['current'],X[j]>=0);check(e['target'],Y[j]>=0)
        check(e['pred'],[v[j] for v in predictions]);check(e['actions'],[k[j] for k in choices])
        check(e['groups'],[ix[j],iy[j]]);check(e['h'],H[j]);check(e['f'],F[j])
        check(e['alternatives'],est[0][j]);check(e['search'],local[j])
    return np.stack([np.mean(k==ch) for k in choices])
def main():
    rows=json.loads((here/'results.json').read_text())
    original=json.loads((here.parent/'486/results.json').read_text())
    for t,(log,F,B) in enumerate(replay()):
        same=[]
        for j,z in enumerate(log):
            assert rows[j]['seed']==original[j]['seed']==48600+j
            for e in original[j]['scores'][1][2*t]['examples']:
                check(F[j,e['i']],e['p'][0][2]);check(B[j,e['i']],e['p'][1][2])
            s,m,d=prev.world(48600+j);v=np.where(m,s,np.nan)
            ids=[]
            for i in range(ages[t]-4):
                if i<2048:ids.append(i)
                elif d[i]<2048:ids[d[i]]=i
            check(z[2],v[ids]);check(z[3],v[np.array(ids)+1]);check(z[-1],s[32769::4])
            r=rows[j]['scores'][t]
            same.append(verify(z,r))
            if j==0:
                alt=assess(*z[:-2],-z[-2],-z[-1])
                for e,o in zip(alt['samples'],r['samples']):check(e['actions'],o['actions'])
        print(t,'fraction reading queried channel',np.mean(same,0))
    stat=json.loads((here/'estimates.json').read_text())
    v=np.array([[q['loss'] for q in r['scores']] for r in rows]).mean(-1)
    l=(v[:,:,:2]+v[:,:,2:])/2;check(stat['error'],l.mean(0))
    idx=np.random.default_rng([487,2]).integers(0,16,(50000,16))
    weights=np.array([np.bincount(r,minlength=16) for r in idx])/16
    for key,val in [('against',l-l[...,0,None]),('saving',l[...,7,None]-l)]:
        for t in (0,1):
            for d,x in enumerate([val[:,t,0],val[:,t,1],val[:,t].mean(1)]):
                lo,hi=np.quantile(weights@x,[.025,.975],axis=0)
                check(stat[key][t][d],np.c_[x.mean(0),lo,hi,(x>0).sum(0),x.min(0)])
    print('all replay, decision and scoring checks verified')
if __name__=='__main__':main()
