from run import *
from pm7.integrated.r521.parts import predict
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def solve(x,y):return np.linalg.lstsq(np.vstack([x,np.eye(8)]),np.vstack([y,np.zeros((8,8))]),rcond=None)[0]
rows=json.loads((here/'results.json').read_text())
for r in rows:
    obs,sign,perm=world(r['seed'],r['d'])
    x=obs[:-1];y=obs[1:]
    p,links,c,raw,h,sub,w,z=run_net(x,y)
    for a in [0,16384]:check(sign[a+24:a+8192,2:],sign[a:a+8192-24,:2])
    if r['seed']==0:
        t=15280;alt=obs.copy();alt[t+1:]*=-1
        check(run_net(alt[:-1],alt[1:])[0][:t+1],p[:t+1])
    dummy=np.arange(8)^1
    for a,b,out,scale in [(x,y,p[:,4],1),(c[:-1],c[1:],h[:-1,0],8)]:
        q,_,log,W=predict(a,b,dummy,dummy);check(out,q[:,0])
        for i in [112,1752,2656]:
            idx,peer,_=log[i]
            cols=[]
            for j in range(8):
                cols.append(np.mean([solve(a[v*64:v*64+64],b[v*64:v*64+64])[:,j] for v in idx[0,:,j]],0))
            mat=np.array(cols).T;check(a[i]@mat,out[i])
            if scale==1:
                check(c[i//8],mat[peer,np.arange(8)])
                check(raw[i//8],np.mean(a[i-8:i,peer]*b[i-8:i],0))
    for j in [111,2000,3012]:
        for n,v in enumerate([c,raw]):check(h[j,n+1],v[j]@solve(v[:j],v[1:j+1]))
        check(h[j,3],c[j]*(c[:j]*c[1:j+1]).sum(0)/(1+(c[:j]**2).sum(0)))
    f=p[:,4:5];check(sub,f+(h-c[:,None]).repeat(8,0)*np.take_along_axis(x,links,axis=1)[:,None])
    check(p[:,:4],f*(1-w)+w*sub);check(p[:,5],sub[:,0])
    for i in range(4):
        j=r['seed']%8;u=z[:,i,j];a=f[:,0,j];b=sub[:,i,j];v=y[:,j]
        den=(v-a)**2+(v-b)**2+1e-8;delta=((v-a)**2-(v-b)**2)/den
        check(u[1:,1],delta[:-1]);check(u[1:,2],(7*u[:-1,2]+delta[:-1])/8)
        check(u[:,3],(a-b)**2/(a*a+b*b+1e-8))
        for t in (6472,13999,24321):
            A=u[:t]*((b-a)/np.sqrt(den))[:t,None];B=((v-a)/np.sqrt(den))[:t]
            q=np.linalg.lstsq(np.vstack([A,np.eye(4)]),np.r_[B,np.zeros(4)],rcond=None)[0]
            check(np.clip(u[t]@q,0,1),w[t,i,j])
    for i,period in enumerate(masks(sign,perm)):
        if i<3:
            a=i*8192+4096;m=np.zeros((N,8),bool)
            for t in range(a+24,a+4096):
                flip=sign[t]!=sign[t-1]
                m[t:min(t+8,a+4096)]|=flip[perm//2]&(perm>=4)
            check(m,period[0])
        for l,mask in enumerate(period):
            assert mask.sum()==r['counts'][i][l]>0
            t,j=np.where(mask)
            check(((p[t,:,j]-y[t,j,None])**2).mean(0),r['cost'][i][l]);check(w[t,:,j].mean(0),r['weights'][i][l])
    for e in r['samples']:
        i=e['t'];j=i//8
        for key,val in [('x',x[i]),('target',y[i]),('out',p[i]),('link',links[i]),('c',c[j]),('raw',raw[j]),('high',h[j]),('nextc',c[j+1]),('nextraw',raw[j+1]),('sub',sub[i]),('weights',w[i]),('features',z[i])]:check(e[key],val)
idx=np.random.default_rng([522,2]).integers(0,16,(50000,16))
for d,s in enumerate(json.loads((here/'estimates.json').read_text())):
    a=rows[d*16:d*16+16];c=np.array([r['cost'] for r in a]);check(s['cost'],c.mean(0))
    for l,m,j,b in np.ndindex(4,4,6,6):
        v=c[:,l,m,b];g=100*(v-c[:,l,m,j])/v
        check(s['effects'][l][m][j][b],[g.mean(),*np.percentile(g[idx].mean(1),[2.5,97.5]),sum(g>0),min(g),g.argmin()])
print('verified delayed drivers, timing, fits at both scales, receiver checks, all observed costs and intervals')
