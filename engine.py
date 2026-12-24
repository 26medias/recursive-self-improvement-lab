"""Batch interface to the two uses of the same search operator in seed.cpp."""
import ctypes as ct
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
LIB=ct.CDLL(str(ROOT/'libseed.so'))
LIVE,FROZEN,RANDOM,CEM,FLIP,TUTOR=range(6)
ARMS=['live','frozen','random','elite','flip']
BASE=ARMS[2:]
def pointer(dtype):
    return np.ctypeslib.ndpointer(dtype,flags='C_CONTIGUOUS')
U,L,I,F,G=[pointer(t) for t in (np.uint32,np.uint64,np.int32,np.float32,np.float64)]
LIB.evolve.argtypes=[F,ct.c_int,ct.c_int,ct.c_int,ct.c_int,U,L,L,I,L,G]
LIB.assess.argtypes=[F,ct.c_int,ct.c_int,ct.c_int,U,L,I,G]
LIB.evolve.restype=LIB.assess.restype=None

def load(part):
    with np.load(ROOT/'vault'/(part+'.npz')) as a:
        return np.ascontiguousarray(a['surface']),a['tasks'].tolist()

def founders(rng,n):
    digits=rng.integers(7,9,(n,12),dtype=np.uint64)
    return (digits<<(4*np.arange(12,dtype=np.uint64))).sum(1)

def streams(rng,shape):
    return rng.integers(1,2**32,shape,dtype=np.uint32)

def batch(x,n,dtype):
    return np.ascontiguousarray(np.broadcast_to(x,(n,)),dtype=dtype)

def evolve(table,gens,seeds,start,mode=LIVE,tutor=0,reps=2):
    n=len(start)
    assert table.shape[1:]==(4,4096) and seeds.shape==(n,2)
    assert gens>=0 and reps>0 and len(table)>0
    codes=np.empty((n,gens+1),np.uint64)
    scores=np.empty((n,gens+1))
    LIB.evolve(table,len(table),reps,n,gens,np.ascontiguousarray(seeds),batch(start,n,np.uint64),
               batch(tutor,n,np.uint64),batch(mode,n,np.int32),codes,scores)
    return codes,scores

def assess(table,seeds,policies,mode=TUTOR,reps=16):
    n=len(policies)
    assert table.shape[1:]==(4,4096) and reps>0
    out=np.empty((n,len(table),6,4))
    LIB.assess(table,len(table),reps,n,batch(seeds,n,np.uint32),
               batch(policies,n,np.uint64),batch(mode,n,np.int32),out)
    return out
