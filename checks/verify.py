"""Independent scalar search, autograd and isolation checks. Run from the repo root."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import *
from landscapes import prepare,train,problem,STEPS
import torch

def train_ad(env,c):
    (tr,val,test),batches,u,v=env
    x,y=tr
    width=32 if c&64 else 8
    scale=1.4 if c&128 else .35
    mom=.9 if c&16 else 0.
    adam=c&8
    eta=(.0005 if adam else .005)*2**(c%8)
    weights=[u[:,:width]*scale/np.sqrt(u.size(0)),torch.zeros(width),
             v[:width]*scale/np.sqrt(width),torch.zeros(y.size(1))]
    for w in weights:w.requires_grad_()
    m=[torch.zeros_like(w) for w in weights]
    r=[torch.zeros_like(w) for w in weights]
    def logits(x):
        a,b,d,e=weights
        act=torch.relu if c&32 else torch.tanh
        return act(x@a+b)@d+e
    for step in range(STEPS):
        ix=batches[step]
        if c&512 and step:ix=torch.cat((ix[:48],hard))
        raw=logits(x[ix])
        hard=ix[(raw.softmax(-1)*y[ix]).sum(1).topk(16,largest=False).indices]
        lr=eta*(1-.95*step/(STEPS-1) if c&256 else 1.)
        loss=torch.nn.functional.cross_entropy(raw,y[ix],label_smoothing=.12 if c&1024 else 0.)
        grads=torch.autograd.grad(loss,weights)
        with torch.no_grad():
            for i,(w,grad) in enumerate(zip(weights,grads)):
                m[i]=mom*m[i]+(1-mom)*grad
                r[i]=.99*r[i]+.01*grad**2
                update=m[i]/(1-mom**(step+1))
                if adam:update/=torch.sqrt(r[i]/(1-.99**(step+1)))+1e-8
                w-=lr*(update+(.02 if c&2048 else 0.)*w)
    result=[]
    with torch.no_grad():
        for split in [val,test]:
            pred=logits(split[0]).softmax(-1)
            result.extend([(1-.5*((pred-split[1])**2).sum(1).mean()).item(),
                (pred.argmax(1)==split[1].argmax(1)).float().mean().item()])
    return result

def stream(s):
    while True:
        s^=(s<<13)&0xffffffff
        s^=s>>17
        s^=(s<<5)&0xffffffff
        yield (s>>8)/2**24

def scalar(table,code,seed):
    w=np.array([((code>>(4*i))&15)*.5-3.75 for i in range(12)])
    slots=1<<np.arange(12)
    results=[]
    for landscape in table:
        seed=(1664525*seed+1013904223)%2**32
        rnd=stream(seed or 1)
        prob=np.full(12,.5)
        records=[]
        best=None
        for i in range(6):
            a=np.array([next(rnd) for _ in range(96)]).reshape(8,12)
            idx=(a<prob)@slots
            ranked=idx[np.argsort(-landscape[0,idx],kind='stable')]
            if best is None or landscape[0,ranked[0]]>landscape[0,best]:best=ranked[0]
            records.append(landscape[:,best])
            s=2*((ranked[:,None]&slots)>0)-1
            features=np.array([2*prob-1,s[:2].mean(0),s[0],2*((best&slots)>0)-1,
                               (s[:4].sum(0)-s[4:].sum(0))/8])
            prob=.04+.92/(1+np.exp(-w[-2:]@np.tanh(w[:10].reshape(2,5)@features)))
        results.append(records)
    return np.array(results)

def main():
    torch.set_num_threads(1)
    codes=[0,63,142,341,560,832,1024,1765,2182,3229,4095]
    for group,i in [('home',0),('school',1),('away',0),('away',4),('away',8)]:
        table,names=load(group)
        f,seed=names[i].split('-')
        env=prepare(f,int(seed),'cpu')
        ref=np.array([train_ad(env,c) for c in codes])
        manual=train(env,codes).T
        gpu=table[i][:,codes].T
        print(f,'max autograd v manual CPU / GPU',np.max(abs(ref-manual)),np.max(abs(ref-gpu)))
        np.testing.assert_allclose(ref,manual,atol=2e-5)
        np.testing.assert_allclose(ref,gpu,atol=2e-5)
    codes=np.load(OUT/'live.npz')['codes'][:12,-1]
    seeds=np.load(OUT/'starts.npz')['exam'][:12]
    a=assess(table,seeds,codes,reps=1)
    for i,c in enumerate(codes):np.testing.assert_array_equal(scalar(table,int(c),int(seeds[i])),a[i])
    print('Independent policy replays',a.shape[:3])
    # Scramble scores that must remain invisible to the decision maker.
    fake=table.copy()
    fake[:,1:]=np.random.default_rng(883).random(fake[:,1:].shape)
    np.testing.assert_array_equal(assess(fake,seeds,codes,reps=1)[...,0],a[...,0])
    z=np.load(OUT/'starts.npz')
    for t in [fake,table]:
        h,s=evolve(t,3,z['dev'][:12],codes)
        if t is fake: expected=(h,s)
        else:
            for v,b in zip(expected,(h,s)):np.testing.assert_array_equal(v,b)
    print('Other metrics are invisible to selection and evolution.')
    with np.load(OUT/'exam.npz') as scores:
        for a in ARMS:
            for g in [0,1]:np.testing.assert_array_equal(scores[a+str(g)],scores['live'+str(g)])
        for trainer in [*BASE,'live32','frozen32']:
            np.testing.assert_array_equal(scores['pupil-'+trainer+'-1'],scores['pupil-live0-1'])
    print('The controls have the same first generation.')
if __name__=='__main__':main()
