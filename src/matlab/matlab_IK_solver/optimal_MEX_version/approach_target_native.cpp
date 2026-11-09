#include "mex.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#else
inline int omp_get_num_procs() { return 1; }
inline int omp_get_thread_num() { return 0; }
#endif

namespace {
constexpr int joints=7, population=500, generations=200;
constexpr double infinity=std::numeric_limits<double>::infinity();

// Marsaglia's 128-layer normal sampler: almost every draw is one multiply.
struct NormalTable {
    uint32_t cutoff[128]; double width[128], density[128];
    NormalTable() {
        constexpr double scale=2147483648.0, area=.00991256303526217;
        double x=3.442619855899, previous=x, q=area/std::exp(-.5*x*x);
        cutoff[0]=uint32_t(x/q*scale); cutoff[1]=0;
        width[0]=q/scale; width[127]=x/scale;
        density[0]=1; density[127]=std::exp(-.5*x*x);
        for(int i=126;i>0;--i) {
            x=std::sqrt(-2*std::log(area/x+std::exp(-.5*x*x)));
            cutoff[i+1]=uint32_t(x/previous*scale); previous=x;
            width[i]=x/scale; density[i]=std::exp(-.5*x*x);
        }
    }
};
const NormalTable normalTable;

struct Random {
    uint64_t a,b;
    static uint64_t mix(uint64_t &s) {
        uint64_t z=(s+=UINT64_C(0x9e3779b97f4a7c15));
        z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
        z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
        return z^(z>>31);
    }
    explicit Random(uint64_t seed) : a(mix(seed)),b(mix(seed)) {}
    static uint64_t rotate(uint64_t x,int n) { return (x<<n)|(x>>(64-n)); }
    uint64_t bits() {
        const uint64_t result=a+b;
        b^=a; a=rotate(a,55)^b^(b<<14); b=rotate(b,36);
        return result;
    }
    double uniform() { return (bits()>>11)*0x1.0p-53; }
    double positive() { return ((bits()>>32)+1.0)/4294967297.0; }
    int index() { return int(((bits()>>32)*population)>>32); }
    double normal() {
        for(;;) {
            const int32_t h=int32_t(bits()>>32);
            const unsigned layer=uint32_t(h)&127;
            const uint32_t magnitude=h<0 ? uint32_t(-int64_t(h)) : uint32_t(h);
            const double x=h*normalTable.width[layer];
            if(magnitude<normalTable.cutoff[layer]) return x;
            if(layer==0) {
                double tail,y;
                do { tail=-std::log(positive())/3.442619855899; y=-std::log(positive()); }
                while(2*y<tail*tail);
                return h>0 ? 3.442619855899+tail : -3.442619855899-tail;
            }
            if(normalTable.density[layer]+uniform()*(normalTable.density[layer-1]-normalTable.density[layer])<std::exp(-.5*x*x)) return x;
        }
    }
};

struct Geometry {
    const double *coefficient;
    double base[12], centre[9], edge[27], tip[3], axis[3], target[3];
    double downCos,downPenalty,plateTop;
    Geometry(const double *cache,const double *d,const double *point=nullptr) : coefficient(cache),downCos(d[29]),downPenalty(d[30]),plateTop(d[31]) {
        std::copy(cache+252,cache+264,base);
        std::copy(cache+264,cache+273,centre);
        std::copy(cache+273,cache+300,edge);
        for(int k=0;k<3;++k) {
            centre[3+k]+=cache[300+k]*d[21];
            centre[6+k]+=cache[303+k]*d[22];
            tip[k]=point ? point[k] : .5*(centre[3+k]+centre[6+k]-edge[15+k]-edge[24+k]);
            axis[k]=2*(edge[k]*d[26]+edge[3+k]*d[27]+edge[6+k]*d[28]);
            target[k]=d[23+k];
        }
    }
    double evaluate(const double *q,double *constraints=nullptr) const {
        double t[12]; std::copy(base,base+12,t);
        for(int k=0;k<joints;++k) {
            const double s=std::sin(q[k]),v=1-std::cos(q[k]);
            double j[12], next[12];
            for(int e=0;e<12;++e) j[e]=coefficient[12*k+e]+s*coefficient[84+12*k+e]+v*coefficient[168+12*k+e];
            for(int col=0;col<4;++col)
                for(int row=0;row<3;++row)
                    next[row+3*col]=t[row]*j[3*col]+t[row+3]*j[3*col+1]+t[row+6]*j[3*col+2]+(col==3?t[row+9]:0);
            std::copy(next,next+12,t);
        }
        const double z=t[2]*axis[0]+t[5]*axis[1]+t[8]*axis[2];
        double lowest=infinity;
        for(int box=0;box<3;++box) {
            const double *c=centre+3*box, *e=edge+9*box;
            const double height=t[11]+t[2]*c[0]+t[5]*c[1]+t[8]*c[2]
                -std::abs(t[2]*e[0]+t[5]*e[1]+t[8]*e[2])
                -std::abs(t[2]*e[3]+t[5]*e[4]+t[8]*e[5])
                -std::abs(t[2]*e[6]+t[5]*e[7]+t[8]*e[8]);
            lowest=std::min(lowest,height);
        }
        if(constraints) { constraints[0]=z-downCos; constraints[1]=plateTop-lowest; }
        if(plateTop>lowest) return infinity;
        if(z>downCos) return downPenalty+z-downCos;
        double squared=0;
        for(int row=0;row<3;++row) {
            const double d=t[row+9]+t[row]*tip[0]+t[row+3]*tip[1]+t[row+6]*tip[2]-target[row];
            squared+=d*d;
        }
        return std::sqrt(squared);
    }
};

struct alignas(64) Candidate { double q[7],fitness; };
inline int tournament(Random &r,const Candidate *p) {
    const int a=r.index(),b=r.index(); return p[b].fitness<p[a].fitness ? b : a;
}
inline double clamp(double x,double low,double high) { return std::min(std::max(x,low),high); }

void solve(const Geometry &geometry,const double *d,double *bestQ,double &bestF) {
    Candidate storage[2][population];
    Candidate *p=storage[0],*next=storage[1];
    double span[7]; for(int k=0;k<7;++k) span[k]=d[14+k]-d[7+k];
    int best=0;
    int threadCount=std::min(8,omp_get_num_procs());
    if(const char *value=std::getenv("FR3_MEX_THREADS"); value && *value)
        threadCount=std::max(1,std::min(16,std::atoi(value)));
    const uint64_t seed=uint64_t(d[32]);
    #pragma omp parallel num_threads(threadCount) shared(p,next,best)
    {
        Random random(seed+UINT64_C(0x9e3779b97f4a7c15)*uint64_t(omp_get_thread_num()+1));
        #pragma omp for schedule(static)
        for(int i=0;i<population;++i) {
            for(int k=0;k<7;++k) p[i].q[k]=i==0 ? clamp(d[k],d[7+k],d[14+k]) : d[7+k]+span[k]*random.uniform();
            p[i].fitness=geometry.evaluate(p[i].q);
        }
        for(int generation=1;generation<=generations;++generation) {
            #pragma omp single
            {
                best=0; for(int i=1;i<population;++i) if(p[i].fitness<p[best].fitness) best=i;
                next[0]=p[best];
            }
            const double remaining=1-double(generation)/generations;
            const double sigma=.1*remaining*remaining*remaining+1e-5;
            #pragma omp for schedule(static)
            for(int i=1;i<population;++i) {
                int a=best,b=best; double blend=0;
                if(i>population/2) { a=tournament(random,p); b=tournament(random,p); blend=random.uniform(); }
                for(int k=0;k<7;++k) {
                    const double centre=p[a].q[k]+blend*(p[b].q[k]-p[a].q[k]);
                    next[i].q[k]=clamp(centre+sigma*span[k]*random.normal(),d[7+k],d[14+k]);
                }
                next[i].fitness=geometry.evaluate(next[i].q);
            }
            #pragma omp single
            { std::swap(p,next); }
        }
    }
    best=0; for(int i=1;i<population;++i) if(p[i].fitness<p[best].fitness) best=i;
    std::copy(p[best].q,p[best].q+7,bestQ); bestF=p[best].fitness;
}

const double *input(const mxArray *a,mwSize count) {
    if(!mxIsDouble(a)||mxIsComplex(a)||mxIsSparse(a)||mxGetNumberOfElements(a)!=count)
        mexErrMsgIdAndTxt("fr3:mex:input","Inputs must be full real double arrays of the expected size.");
    const double *p=mxGetDoubles(a);
    for(mwSize i=0;i<count;++i) if(!std::isfinite(p[i])) mexErrMsgIdAndTxt("fr3:mex:finite","Inputs must be finite.");
    return p;
}
}

void mexFunction(int nlhs,mxArray *plhs[],int nrhs,const mxArray *prhs[]) {
    if((nrhs!=2&&nrhs!=3)||nlhs>2) mexErrMsgIdAndTxt("fr3:mex:usage","Use [q,f]=approach_target_native(cache,dynamic), or [f,c]=approach_target_native(cache,dynamic,P).");
    const mwSize dynamicCount=mxGetNumberOfElements(prhs[1]);
    if(dynamicCount!=33&&dynamicCount!=36) mexErrMsgIdAndTxt("fr3:mex:input","Dynamic inputs must contain 33 or 36 values.");
    const double *cache=input(prhs[0],306), *dynamic=input(prhs[1],dynamicCount);
    for(int k=0;k<7;++k) if(dynamic[7+k]>dynamic[14+k]) mexErrMsgIdAndTxt("fr3:mex:bounds","Lower joint bounds exceed upper bounds.");
    const Geometry geometry(cache,dynamic,dynamicCount==36 ? dynamic+33 : nullptr);
    if(nrhs==3) {
        const mwSize count=mxGetN(prhs[2]);
        if(mxGetM(prhs[2])!=7) mexErrMsgIdAndTxt("fr3:mex:population","P must have seven rows.");
        const double *p=input(prhs[2],7*count);
        plhs[0]=mxCreateUninitNumericMatrix(count,1,mxDOUBLE_CLASS,mxREAL);
        double *f=mxGetDoubles(plhs[0]),*c=nullptr;
        if(nlhs>1) { plhs[1]=mxCreateUninitNumericMatrix(count,2,mxDOUBLE_CLASS,mxREAL); c=mxGetDoubles(plhs[1]); }
        for(mwSize i=0;i<count;++i) { double constraint[2]; f[i]=geometry.evaluate(p+7*i,constraint); if(c) { c[i]=constraint[0];c[count+i]=constraint[1]; } }
    } else {
        double q[7],f; solve(geometry,dynamic,q,f);
        plhs[0]=mxCreateUninitNumericMatrix(1,7,mxDOUBLE_CLASS,mxREAL);
        std::copy(q,q+7,mxGetDoubles(plhs[0]));
        if(nlhs>1) plhs[1]=mxCreateDoubleScalar(f);
    }
}
