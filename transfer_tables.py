"""Additional held-out generated cases, with no changes to the original data generator."""
import argparse
import landscapes as ls
from sklearn import datasets
from sklearn.model_selection import train_test_split
import numpy as np
original=ls.problem
def extra(family,seed):
    if family not in ('moons','circles','blobs','noisy'):return original(family,seed)
    args=dict(n_samples=1200,random_state=seed)
    if family=='moons':x,y=datasets.make_moons(noise=.18,**args)
    if family=='circles':x,y=datasets.make_circles(noise=.12,factor=.48,**args)
    if family=='blobs':x,y=datasets.make_blobs(n_features=8,centers=6,cluster_std=5.,**args)
    if family=='noisy':x,y=datasets.make_classification(n_features=18,n_informative=8,n_classes=4,flip_y=.08,**args)
    train,other=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=seed)
    val,test=train_test_split(other,test_size=.5,stratify=y[other],random_state=seed+17)
    x=(x-x[train].mean(0))/np.maximum(x[train].std(0),.05)
    return [(np.ascontiguousarray(x[i],np.float32),np.ascontiguousarray(y[i],np.int64)) for i in [train,val,test]]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    ls.torch.set_num_threads(4)
    ls.torch.backends.cuda.matmul.allow_tf32=False
    ls.problem=extra
    ls.SETS['reschool']=[(f,400+s) for f in ('nearest','vote','interaction') for s in range(3)]
    ls.SETS['challenge']=[(f,500+s) for f in ('moons','circles','blobs','noisy') for s in range(3)]
    for split in ['reschool','challenge']:ls.build(split,args.device,512)
