import numpy as np
def sufficient(x,y):
    return np.column_stack([(x[:,:,None]*x[:,None,:]).reshape(-1,16),x*y[:,None],np.ones(len(y))])
def solve(s):
    G=s[:,:16].reshape(-1,4,4)+.002*np.maximum(1,s[:,20])[:,None,None]*np.eye(4)
    return np.linalg.solve(G,s[:,16:20,None])[:,:,0]
class Ties:
    def __init__(self,n,refs):
        self.refs=refs;self.s=np.zeros((len(refs),n));self.mass=0
        self.diag=(np.arange(len(refs)),refs)
    def routing(self):
        self.s[self.diag]=1
        links=self.s>.5
        return links,self.s.argmax(0),links.any(0)
    def update(self,x,y):
        g=x*y[:,None];self.mass=self.mass*(191/192)+1
        self.s+=(g[self.refs]@g.T-self.s)/self.mass
def random_ties(rank,count):
    mask=rank<count[:,None]
    return mask,np.where(mask,rank,rank.shape[1]).argmin(0),mask.any(0)

class Memory:
    def __init__(self,n):
        self.bank=np.zeros((512,n,21))
    def read(self,c,x,route):
        M,idx,ok=route
        return (x*solve(self.bank[c])[idx]).sum(1)*ok
    def write(self,c,v,route):
        self.bank[c]+=route[0].astype(float)@v
def past(hist,x,route=None):
    if not hist:return np.zeros(len(x))
    v=sum(sufficient(a,b) for a,b in hist)
    if route is None:return (solve(v)*x).sum(1)
    mask,idx,ok=route
    return (solve(mask.astype(float)@v)[idx]*x).sum(1)*ok
