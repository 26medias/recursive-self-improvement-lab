// A 12-weight, sign-symmetric neural search rule. No gradient training here.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using Code=uint64_t;
constexpr int D=12, W=48, POP=8, ROUNDS=6;
constexpr int LIVE=0, FROZEN=1, RANDOM=2, CEM=3, FLIP=4, TUTOR=5;
constexpr int MIX_LIVE=6, MIX_FROZEN=7, MIX_TUTOR=8;
constexpr int MT=4; // validation skill, validation accuracy, test skill, test accuracy

struct Stream {
    uint32_t s;
    Stream(uint32_t a):s(a?a:1){}
    uint32_t next(){s^=s<<13;s^=s>>17;s^=s<<5;return s;}
    float uniform(){return (next()>>8)*(1.f/16777216.f);}
};
// Distinct recurrence for seeding episodes, avoiding shifted xorshift streams.
struct Episodes {
    uint32_t s;
    Episodes(uint32_t seed):s(seed){}
    uint32_t next(){s=1664525u*s+1013904223u;return s;}
};
struct Rule {
    float w[12];
    Rule(Code c) {
        for(int i=0;i<12;i++)w[i]=float((c>>(4*i))&15)*.5f-3.75f;
    }
    float operator()(float prior,float elite,float best,float record,float contrast) const {
        float z=0;
        for(int h=0;h<2;h++){
            const float *a=w+h*5;
            float hval=prior*a[0]+elite*a[1]+best*a[2]+record*a[3]+contrast*a[4];
            z+=std::tanh(hval)*w[10+h];
        }
        return .04f+.92f/(1.f+std::exp(-z));
    }
};
inline float sign(Code code,int bit){ return ((code>>bit)&1)?1.f:-1.f; }

template<int B> struct Search {
    float p[B];
    Code best;
    double score;
    Stream rng;
    Search(uint32_t seed,Code c=0,double f=-1):best(c),score(f),rng(seed){std::fill_n(p,B,.5f);}
    Code draw(){
        Code code=0;
        for(int j=0;j<B;j++) code|=Code(rng.uniform()<p[j])<<j;
        return code;
    }
    template<class Objective> void step(int mode,Code policy,Objective fitness,bool self=false){
        Code candidates[POP]; double scores[POP];
        int order[POP];
        for(int i=0;i<POP;i++){
            candidates[i]=draw();
            scores[i]=fitness(candidates[i]);
            if(scores[i]>score){score=scores[i];best=candidates[i];}
            int k=i;
            while(k>0&&scores[order[k-1]]<scores[i]){
                order[k]=order[k-1];k--;
            }
            order[k]=i;
        }
        if(mode==RANDOM) return;
        // In the live arm, the newly selected winner writes the next distribution.
        Rule rule(self?best:policy);
        for(int j=0;j<B;j++){
            if(mode==FLIP){
                p[j]=sign(best,j)>0?1.f-1.f/B:1.f/B;
                continue;
            }
            float elite=.5f*(sign(candidates[order[0]],j)+sign(candidates[order[1]],j));
            // Exploratory fixed rules. Modes 150..200 copy the record.
            // Modes 250..300 copy the elite consensus, breaking ties at random.
            if(mode>=150){
                const float source=mode<=200?sign(best,j):elite;
                const float rate=(mode-(mode<=200?100:200))/100.f;
                p[j]=.5f+(rate-.5f)*source;
                continue;
            }
            if(mode==CEM){
                p[j]=std::clamp(.5f*p[j]+.25f*(elite+1),.04f,.96f);
                continue;
            }
            float diff=0;
            for(int k=0;k<POP;k++)
                diff+=sign(candidates[order[k]],j)*(k<POP/2?1:-1);
            p[j]=rule(2*p[j]-1,elite,sign(candidates[order[0]],j),sign(best,j),diff/POP);
            if(mode>=MIX_LIVE && mode<=MIX_TUTOR){
                static_assert(W==4*D);
                p[j]=.25f*p[j]+.75f*((best>>j)&1);
            }
        }
    }
};
struct Panel {
    const float *table;
    int tasks,reps;
    uint32_t seed;
    double fitness(Code code) const {
        double sum=0;
        Episodes seeds(seed);
        for(int t=0;t<tasks;t++){
            const float *data=table+t*MT*(1<<D);
            for(int rep=0;rep<reps;rep++){
                Search<D> s(seeds.next());
                for(int k=0;k<ROUNDS;k++){
                    s.step(TUTOR,code,[&](Code c){return data[c];});
                    sum+=s.score;
                }
            }
        }
        return sum/(tasks*reps*ROUNDS);
    }
};
// Each row of inputs is a separate lineage. All modes consume eight trials per generation.
extern "C" void evolve(const float *table,int tasks,int reps,int runs,int gens,
                        const uint32_t *seeds,const Code *start,const Code *tutor,
                        const int *mode,Code *history,double *scores){
    #pragma omp parallel for schedule(dynamic,2) num_threads(10)
    for(int i=0;i<runs;i++){
        const Panel panel{table,tasks,reps,seeds[2*i]};
        auto fit=[&](Code c){return panel.fitness(c);};
        Search<W> s(seeds[2*i+1],start[i],fit(start[i]));
        for(int g=0;g<=gens;g++){
            if(g)s.step(mode[i],(mode[i]==FROZEN || mode[i]==MIX_FROZEN)?start[i]:tutor[i],
                        fit,mode[i]==LIVE || mode[i]==MIX_LIVE);
            int offset=i*(gens+1)+g;
            history[offset]=s.best;scores[offset]=s.score;
        }
    }
}
// Paired evaluation streams. A bit string can be scored only via the validation channel.
// Gather measurements of the selected item after each round. These never feed back.
extern "C" void assess(const float *table,int tasks,int reps,int runs,const uint32_t *seeds,
                        const Code *policies,const int *mode,double *out){
    #pragma omp parallel for schedule(dynamic,2) num_threads(10)
    for(int i=0;i<runs;i++){
        Episodes seeds_i(seeds[i]);
        for(int t=0;t<tasks;t++){
            const float *data=table+t*MT*(1<<D);
            double *dst=out+(i*tasks+t)*ROUNDS*MT;
            std::fill_n(dst,ROUNDS*MT,0.);
            for(int r=0;r<reps;r++){
                Search<D> s(seeds_i.next());
                for(int k=0;k<ROUNDS;k++){
                    s.step(mode[i],policies[i],[&](Code c){return data[c];});
                    for(int m=0;m<MT;m++) dst[k*MT+m]+=data[m*(1<<D)+s.best]/double(reps);
                }
            }
        }
    }
}
