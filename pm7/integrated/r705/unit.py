import numpy as np
from pm7.integrated.r704.unit import back,answer
def windows(b):
    return np.column_stack([np.ones(128)]+[b[j:j+128] for j in range(4)])
class Memory:
    def __init__(self):
        self.s=np.zeros((33,33))
    def learn(self,b):
        a=windows(b);self.s+=a.T@a
    def fit(self):
        v=self.s
        W=np.linalg.solve(v[:9,:9]+np.eye(9),v[:9,9:])
        c=v[9:,9:]-v[9:,:9]@W
        def link(j,k):
            return np.linalg.solve(c[j:j+8,j:j+8]+np.eye(8),c[j:j+8,k:k+8])
        return W,c,[link(0,8),link(8,16)],link(0,16)
    def offer(self,h,g):
        w,c,links,allmap=self.fit()
        x,_,z=np.split(np.column_stack([np.ones(len(h)),h])@w,3,1)
        base=((z-h)[:,None]*g).sum(2)
        u=back([m[None] for m in links],g)
        var=np.diag(c)[:8].clip(1e-8)
        cov=u@c[:8,:8]
        direct=g@c[:8,16:].T
        choose=lambda v:abs(v/np.sqrt(var)).argmax(2)
        return dict(x=x,base=base,u=u,var=var,cov=cov,j=choose(cov),direct=direct,dj=choose(direct),full=g@allmap.T)
def evaluate(a,b,x,r):
    j=a['j']
    index=np.stack([j,j[:,::-1],r.integers(0,8,j.shape),abs(a['u']).argmax(2),np.full_like(j,a['var'].argmax()),-np.ones_like(j),a['dj'],b['j'],-2*np.ones_like(j)],2)
    out=[]
    for m,ix in enumerate(index.transpose(2,0,1)):
        d=b if m==7 else a
        residual=x-d['x']
        if m==5:p=d['base']
        elif m==8:p=d['base']+(d['full']*residual[:,None]).sum(2)
        else:p=d['base']+answer(d['direct' if m==6 else 'cov']/d['var'],ix,residual)
        out.append(p)
    return index,np.stack(out,2)
