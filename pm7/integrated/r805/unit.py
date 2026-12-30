from pm7.integrated.r804.unit import *
def clockvotes(bits):
    return np.sign((bits[:,1:]!=bits[:,:-1]).sum(1)-4)
def exchange(ctx,v,G):
    a=np.arange(8);b=np.arange(8,40)
    return np.column_stack([ctx.predict(np.r_[np.zeros(8),v[b]],b,G)[:,:8],
                            ctx.predict(np.r_[v[a],np.zeros(32)],a,G)[:,8:]])
