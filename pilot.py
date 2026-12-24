from engine import *
import time

if __name__=='__main__':
    rng=np.random.default_rng(364)
    start,streams_i=founders(rng,16),streams(rng,(16,2))
    fresh=streams(rng,16)
    home,_=load('home')
    for arm in range(5):
        st=time.monotonic()
        codes,fit=evolve(home,24,streams_i,start,arm)
        times=[0,1,2,4,8,16,24]
        scores=assess(home,np.repeat(fresh,len(times)),codes[:,times].ravel()).reshape(16,len(times),10,6,4)
        print(ARMS[arm],round(time.monotonic()-st,2),'training',fit[:,times].mean(0).round(5),
              'fresh',scores[...,0].mean((0,2,3)).round(5),flush=True)
    for arm in [RANDOM,CEM,FLIP]:
        print(ARMS[arm],'fixed',assess(home,fresh,start,arm)[...,0].mean())
