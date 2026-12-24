"""Build finite search environments. All random samples are paired across recipes."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
import torch

ROOT=Path(__file__).resolve().parent
STEPS=48
N=4096
SWITCHES=['Rate 1','Rate 2','Rate 4','Adam','Momentum','ReLU','32 units','Large init',
          'Rate decay','Replay','Smoothing','Weight decay']
SETS={
    'home': [(f,100+s) for f in ['linear','xor','rings','wave','teacher'] for s in range(2)],
    'school': [(f,200+s) for f in ['nearest','vote','interaction'] for s in range(2)],
    'away': [(f,300+s) for f in ['digits','wine','iris'] for s in range(4)]}

def problem(family,seed):
    rng=np.random.default_rng(seed)
    if family in ('digits','wine','iris'):
        x,y=getattr(datasets,'load_'+family)(return_X_y=True)
    else:
        d=12 if seed%2==0 else 24
        x=rng.normal(size=(1200,d))
        z=x@np.linalg.qr(rng.normal(size=(d,d)))[0]
        a,b,c,e=z[:,:4].T
        if family=='linear': t=z[:,:4]
        if family=='xor': t=np.stack([a*b,-a*b],1)
        if family=='rings':
            rad=a*a+b*b+c*c
            t=-abs(rad[:,None]-np.array([.4,2.5,5.5]))
        if family=='wave': t=np.stack([np.sin(2*a)+b*.4,c,e*np.sin(b)],1)
        if family=='teacher':
            t=np.tanh(z@rng.normal(size=(d,16)))@rng.normal(size=(16,5))
        if family=='nearest':
            centres=rng.normal(size=(5,d))
            t=-((z[:,None]-centres)**2).sum(2)
        if family=='vote': t=np.sign(z[:,:9]).reshape(-1,3,3).sum(2)
        if family=='interaction': t=np.stack([a*b+c,c*e+a,b*e-a,-a*c+e],1)
        y=(t+rng.normal(size=t.shape)*.09*t.std()).argmax(1)
    train,other=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=seed)
    val,test=train_test_split(other,test_size=.5,stratify=y[other],random_state=seed+17)
    x=(x-x[train].mean(0))/np.maximum(x[train].std(0),.05)
    return [(np.ascontiguousarray(x[i],np.float32),np.ascontiguousarray(y[i],np.int64)) for i in [train,val,test]]

def prepare(family,seed,device):
    data=problem(family,seed)
    d=data[0][0].shape[1]
    k=int(data[0][1].max())+1
    def tensor(x): return torch.as_tensor(x,device=device)
    rng=np.random.default_rng(seed+1000)
    batches=tensor(rng.integers(len(data[0][0]),size=(STEPS,64)))
    w1=tensor(rng.standard_normal((d,32)).astype('f'))
    w2=tensor(rng.standard_normal((32,k)).astype('f'))
    sets=[(tensor(x),tensor(np.eye(k,dtype='f')[y])) for x,y in data]
    return sets,batches,w1,w2

def train(env,indices):
    sets,batches,u,v=env
    x,y=sets[0]
    ids=torch.as_tensor(indices,device=x.device)
    n=len(ids)
    def switch(b): return ((ids>>b)&1).bool()[:,None,None]
    adam=switch(3)
    beta=switch(4).float()*.9
    wide=switch(6)
    width=8+24*wide.float()
    mask=(torch.arange(32,device=x.device)<width).float()
    scale=.35+switch(7).float()*1.05
    base=torch.where(adam,.0005,.005)*2.**(ids%8)[:,None,None]
    wd=switch(11).float()*.02
    smoothing=.12*switch(10).float()
    sizes=[(n,1,32),(n,1,y.size(1))]
    params=[u*scale/np.sqrt(u.size(0)),torch.zeros(sizes[0],device=x.device),
            v*scale/width.sqrt(),torch.zeros(sizes[1],device=x.device)]
    m=[torch.zeros_like(w) for w in params]
    r=[torch.zeros_like(w) for w in params]
    def forward(inp):
        a=inp.bmm(params[0])+params[1]
        h=torch.where(switch(5),a.relu(),a.tanh())*mask
        p=(h.bmm(params[2])+params[3]).softmax(-1)
        return h,p
    for t in range(STEPS):
        ix=batches[t].expand(n,-1)
        if t:
            ix=torch.cat((ix[:,:48],torch.where(switch(9).squeeze(-1),hard,ix[:,48:])),1)
        inp=x[ix]
        target=y[ix]
        h,p=forward(inp)
        hard=ix.gather(1,(p*target).sum(2).topk(16,largest=False).indices)
        dz=(p-target*(1-smoothing)-smoothing/y.size(1))/64
        dh=dz.bmm(params[2].transpose(1,2))*torch.where(switch(5),(h>0).float(),1-h*h)*mask
        grads=[inp.transpose(1,2).bmm(dh),dh.sum(1,keepdim=True),
               h.transpose(1,2).bmm(dz),dz.sum(1,keepdim=True)]
        lr=base*torch.where(switch(8),1-.95*t/(STEPS-1),1.)
        for i,(w,g) in enumerate(zip(params,grads)):
            m[i]=beta*m[i]+g*(1-beta)
            r[i]=.99*r[i]+.01*g.square()
            momentum=m[i]/(1-beta**(t+1))
            step=torch.where(adam,momentum/((r[i]/(1-.99**(t+1))).sqrt()+1e-8),momentum)
            w.sub_(lr*(step+wd*w))
    def metrics(split):
        features,label=sets[split]
        p=forward(features.expand(n,-1,-1))[1]
        skill=1-.5*(p-label).square().sum(2).mean(1)
        acc=(p.argmax(2)==label.argmax(1)).float().mean(1)
        return skill,acc
    return torch.stack((*metrics(1),*metrics(2)),0).cpu().numpy()

def build(split,device,batch):
    tables=[]
    for family,seed in SETS[split]:
        start=time.monotonic()
        env=prepare(family,seed,device)
        table=np.concatenate([train(env,range(i,min(N,i+batch))) for i in range(0,N,batch)],axis=1)
        assert table.shape==(4,N) and np.isfinite(table).all() and 0<=table.min()<=table.max()<=1
        tables.append(table)
        print(split,family,seed,round(time.monotonic()-start,2),'s',flush=True)
    file=ROOT/'vault'/f'{split}.npz'
    np.savez_compressed(file,surface=np.stack(tables),tasks=[f'{f}-{s}' for f,s in SETS[split]])
    print(file.name,hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=SETS)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--batch',type=int,default=512)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    build(args.split,args.device,args.batch)
