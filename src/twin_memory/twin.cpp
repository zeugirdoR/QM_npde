#include <vector>
#include <complex>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
using namespace std;
using C=complex<double>;
using V=vector<double>;
struct RNG{
    mt19937_64 r;
    RNG(uint64_t s):r(s){}
    double operator()(){return (r()>>11)*0x1.0p-53;}
};
struct Trig{
    double c,s;Trig(double a=0.):c(cos(a)),s(sin(a)){}
};
struct Pulse{
    int w,N,L;
    Trig g;C phase;
    vector<Trig> a,b;
    vector<C> psi;vector<int> pairs;
    Pulse(int width,double gamma,int steps):w(width),N(1<<w),L(steps),g(gamma),phase(g.c,g.s),a(w),b(w),psi(N){
        for(int j=0;j<2;j++)for(int i=j;i+1<w;i+=2)pairs.push_back(i);
    }
    void load(const double* X,const double* Y,int sign){
        for(int i=0;i<w;i++){a[i]=Trig(X[i]/(2*L));b[i]=Trig(sign*Y[i]/(2*L));}
    }
    void write(const vector<Trig>&t){
        for(int i=0;i<w;i++){
            int step=1<<i;double c=t[i].c,s=t[i].s;
            for(int j=0;j<N;j+=2*step)for(int k=j;k<j+step;k++){
                C x=psi[k],y=psi[k+step];psi[k]=x*c-y*s;psi[k+step]=x*s+y*c;
            }
        }
    }
    void mix(bool inv){
        double c=g.c,s=inv?-g.s:g.s;C p=inv?conj(phase):phase;
        for(int j=0;j<w-1;j++){
            int d=1<<pairs[inv?w-2-j:j];
            for(int k=0;k<N;k+=4*d)for(int i=k;i<k+d;i++){
                C x=psi[i+2*d],y=psi[i+d];
                psi[i+2*d]=x*c-y*s;psi[i+d]=x*s+y*c;
                psi[i+3*d]*=p;
            }
        }
    }
    // 0 entire coherent evolution, 1 single round, 2 first bridge, 3 between bridges, 4 last bridge.
    void column(int z,int stage,V& out){
        fill(psi.begin(),psi.end(),C(0));psi[z]=1.;
        if(stage==2){write(a);mix(false);}
        else if(stage==3){write(b);mix(true);write(a);mix(false);}
        else if(stage==4){write(b);mix(true);}
        else for(int r=0;r<(stage==0?L:1);r++){write(a);mix(false);write(b);mix(true);}
        out.resize(N);for(int j=0;j<N;j++)out[j]=norm(psi[j]);
    }
    void apply_deph(V& p){
        auto flip=[&](int i,double v){
            int d=1<<i;
            for(int z=0;z<N;z++)if(!(z&d)){
                double u=(p[z+d]-p[z])*v;p[z]+=u;p[z+d]-=u;
            }
        };
        for(int r=0;r<L;r++)for(int m=0;m<2;m++){
            const auto& t=m?b:a;
            for(int i=0;i<w;i++)flip(i,t[i].s*t[i].s);
            for(int j=0;j<w-1;j++){
                int d=1<<pairs[m?w-2-j:j];
                for(int z=0;z<N;z++)if((z&(3*d))==d){
                    double u=(p[z+d]-p[z])*g.s*g.s;p[z]+=u;p[z+d]-=u;
                }
            }
        }
    }
    int classical(RNG& rnd){
        int z=0;
        for(int r=0;r<L;r++)for(int m=0;m<2;m++){
            const auto& t=m?b:a;
            for(int i=0;i<w;i++)if(rnd()<t[i].s*t[i].s)z^=1<<i;
            for(int j=0;j<w-1;j++){
                int i=pairs[m?w-2-j:j];
                if((((z>>i)^(z>>(i+1)))&1)&&rnd()<g.s*g.s)z^=3<<i;
            }
        }
        return z;
    }
    void eval(int mode,int shots,RNG& rnd,V& p){
        fill(p.begin(),p.end(),0.);p[0]=1.;
        if(mode==3){
            if(!shots){apply_deph(p);return;}
            fill(p.begin(),p.end(),0.);
            for(int k=0;k<shots;k++)p[classical(rnd)]++;
            for(double& v:p)v/=shots;
            return;
        }
        vector<int> stages;
        if(mode==0)stages={0};
        if(mode==1)stages.assign(L,1);
        if(mode==2){stages.assign(L+1,3);stages[0]=2;stages.back()=4;}
        if(!shots){
            V next(N),t;
            for(int stage:stages){
                fill(next.begin(),next.end(),0.);
                for(int z=0;z<N;z++)if(p[z]>0.){
                    column(z,stage,t);
                    for(int j=0;j<N;j++)next[j]+=p[z]*t[j];
                }
                p.swap(next);
            }
            return;
        }
        vector<V> cache(mode==0?1:mode==1?N:2*N+1);
        fill(p.begin(),p.end(),0.);
        for(int k=0;k<shots;k++){
            int z=0;
            for(int stage:stages){
                int key=stage<=2?z:1+z+(stage==4?N:0);
                auto& t=cache[key];
                if(t.empty()){
                    column(z,stage,t);
                    for(int j=1;j<N;j++)t[j]+=t[j-1];t.back()=1.;
                }
                z=upper_bound(t.begin(),t.end(),rnd())-t.begin();
            }
            p[z]++;
        }
        for(double& v:p)v/=shots;
    }
};
extern "C" void calc(int w,double gamma,int L,int mode,int shots,int B,const double* X,const double* Y,uint64_t seed,double* out,double* full){
    Pulse p(w,gamma,L);RNG rng(seed);V v(1<<w);
    for(int r=0;r<B;r++)for(int k=0;k<2;k++){
        p.load(X+r*w,Y+r*w,k?-1:1);p.eval(mode,shots,rng,v);
        double* a=out+(k*B+r)*w;fill_n(a,w,0.);
        for(int j=1;j<p.N;j++)if(v[j]>0.)for(int z=j;z;z&=z-1)a[__builtin_ctz(z)]+=v[j];
        if(full)copy(v.begin(),v.end(),full+(k*B+r)*p.N);
    }
}
