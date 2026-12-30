from pathlib import Path
import numpy as np,json,itertools
here=Path(__file__).resolve().parent
def device(rng,n):
    mats=np.array([np.eye(n,dtype=int)[rng.permutation(n)] for _ in range(3)])
    i=rng.integers(n);mats[2,i]=0
    i,j=rng.choice(np.argwhere(mats[2]==0));mats[2,i,j]=1
    rng.shuffle(mats)
    S=(np.arange(2**n)[:,None]>>np.arange(n))&1
    P=((S@mats)>0)@(2**np.arange(n))
    return mats,P.T
def outcome(P,s):
    x=1
    for c in s:x=P[x,int(c)]
    return int(x&1)
def check(P,B,ends):
    todo=[(1,0,'')];seen={(1,0)}
    for x,z,path in todo:
        if x%2!=ends[z]:return path
        for i in range(3):
            pair=P[x,i],B[z,i]
            if pair not in seen:seen.add(pair);todo.append((*pair,path+str(i)))
    return None
def learn(k,P,tests,held,actual,rng):
    deck=[''];cache={};reps=[''];trace=[];miss=[];checks=set()
    if k in ['fixed','wide']:deck+=list('012')
    if k=='wide':deck+=[''.join(t) for t in itertools.product('012',repeat=2)]
    def ask(path):
        if path not in cache:cache[path]=outcome(P,path)
        return cache[path]
    def vec(p):return tuple(ask(p+d) for d in deck)
    def predict(s):
        x=0
        for c in s:x=B[x,int(c)]
        return ends[x]
    for it in range(13):
        ids={vec(s):i for i,s in enumerate(reps)};assert len(ids)==len(reps)
        rows=[]
        for p in reps:
            row=[]
            for c in '012':
                w=vec(p+c)
                if w not in ids:ids[w]=len(ids);reps.append(p+c)
                row.append(ids[w])
            rows.append(row)
        B=np.array(rows);ends=np.array([ask(x) for x in reps])
        trace.append(len(reps))
        if k in ['fixed','wide'] or it==12:break
        for path in tests:
            checks.add(path)
            if ask(path)!=predict(path):break
        else:break
        states=[0]
        for c in path:states.append(B[states[-1],int(c)])
        story=dict(path=path,truth=ask(path),pred=predict(path))
        if k=='witness':
            left=0;right=len(path)
            while right-left>1:
                mid=(left+right)//2
                if ask(reps[states[mid]]+path[mid:])==ask(path):left=mid
                else:right=mid
            x=reps[states[left]]+path[left];y=reps[states[right]];suffix=path[right:]
            assert vec(x)==vec(y) and ask(x+suffix)!=ask(y+suffix) and suffix not in deck
            story.update(x=x,y=y,suffix=suffix,before=vec(x),after=[ask(x+suffix),ask(y+suffix)])
            deck.append(suffix)
        else:
            opts=[path[i:] for i in range(len(path)) if path[i:] not in deck]
            if k=='all':deck+=opts
            elif opts:deck.append(str(rng.choice(opts)))
            else:
                while True:
                    d=''.join(map(str,rng.integers(3,size=rng.integers(1,21))))
                    if d not in deck:deck.append(d);break
        miss.append(story)
    if k=='witness':assert np.all(np.diff(trace)>0)
    bad=check(P,B,ends);z=np.zeros(len(held),int)
    for c in held.T:z=B[z,c]
    pred=ends[z]
    return dict(states=len(reps),deck=deck,reps=reps,trace=trace,events=miss,queries=len(cache),validation=len(checks),exact=bad is None,bad=bad,entries=B.size+len(ends),pred=pred[:6],error=(pred!=actual).mean(),B=B,ends=ends)
def run(seed,n):
    rng=np.random.default_rng([seed,n]);mats,P=device(rng,n)
    tests=[''.join(map(str,rng.integers(3,size=rng.integers(1,21)))) for _ in range(512)]
    held=rng.integers(3,size=(2048,32));x=np.ones(len(held),int)
    for c in held.T:x=P[x,c]
    actual=x%2
    models={k:learn(k,P,tests,held,actual,rng) for k in ['witness','random','fixed','wide','all']}
    return dict(mats=mats,models=models,inputs=held[:6],target=actual[:6])
if __name__=='__main__':
    rows=[dict(seed=i,**{str(n):run(i,n) for n in (2,3,4)}) for i in range(17700,17720)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
