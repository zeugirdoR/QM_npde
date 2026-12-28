// Exact column-by-column sampling of a jointly measured group of row labels.
// All stochastic choices below are internal to the classical simulator.
#include <vector>
#include <complex>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstdint>
using C=std::complex<double>;
using V=std::vector<double>;
using I=std::vector<int>;
struct RNG{
 std::mt19937_64 gen;
 RNG(uint64_t seed):gen(seed){}
 double operator()(){return (gen()>>11)*0x1.0p-53;}
 int cdf(const double*p,int n){return std::min(n-1,int(std::upper_bound(p,p+n,(*this)())-p));}
};
struct Block{
 int n=0; I words; V v,cdf,mid,full;
 void init(int G,double t,int mode,const I& index){
   n=words.size();
   v.assign(n*n,0);for(int j=0;j<n;j++)v[j*n+j]=1;
   double c=std::cos(t),s=std::sin(t); // t is a half-angle
   for(int k=0;k<2*(G-1);k++){
     int edge=std::min(k,2*G-3-k);
     for(int j=0;j<n;j++)if(((words[j]>>edge)&3)==2){
        int h=index[words[j]^(3<<edge)];
        for(int i=0;i<n;i++){
            double &x=v[i*n+j],&y=v[i*n+h]; // [input, output]
            double a=x,b=y;
            if(mode==3){double d=s*s*(b-a);x+=d;y-=d;}
            else{x=c*a-s*b;y=s*a+c*b;}
        }
     }
   }
   cdf.resize(n*n);
   for(int i=0;i<n;i++){double a=0;for(int j=0;j<n;j++){double z=v[i*n+j];a+=mode==3?z:z*z;cdf[i*n+j]=a;}cdf[i*n+n-1]=1.;}
   if(mode==2||mode==3){
     mid.assign(n*n,0);
     for(int i=0;i<n;i++){
         double total=0;
         for(int j=0;j<n;j++){
            double q=0;
            for(int k=0;k<n;k++){double d=v[i*n+k]*v[j*n+k];q+=mode==3?d:d*d;}
            mid[i*n+j]=(total+=q);
         }
         mid[i*n+n-1]=1.;
     }
   }
 }
};
template<class T>inline T ph(int z){
 if constexpr(std::is_same_v<T,double>)return (__builtin_popcount(z)&1)?-1.:1.;
 else{const C lut[4]={{1.,0.},{0.,1.},{-1.,0.},{0.,-1.}};return lut[__builtin_popcount(z)&3];}
}
template<class T>inline double norm2(T z){if constexpr(std::is_same_v<T,double>)return z*z;else return std::norm(z);}
template<class T>void sample(int m,int b,int g,double a,double u,int mode,int S,const int* input,int* output,uint64_t seed,const int* forced,double* mass){
 int d=m/b,D=1<<g; RNG rng(seed);I ix(D),order(m);
 std::vector<Block> v(b*(g+1));int maxsize=0;
 for(int z=0;z<D;z++){
    int w=__builtin_popcount(z);ix[z]=v[w].words.size();
    for(int p=0;p<b;p++)v[p*(g+1)+w].words.push_back(z);
 }
 for(int p=0;p<b;p++)for(int w=0;w<=g;w++){
    Block& B=v[p*(g+1)+w];B.init(g,.5*a*std::exp2(-u*p),mode,ix);
    maxsize=std::max(maxsize,B.n);
 }
 std::vector<T> phase(D),psi(maxsize),buf(maxsize),A(maxsize);
 for(int i=0;i<D;i++)phase[i]=ph<T>(i);
 for(int k=0;k<m;k++)order[k]=(k%d)*b+k/d;
 I x(m+1),y(m),out(m);
 const Block empty{1,{0},{1},{1},{1},{}};
 std::vector<const Block*> cols(m+1);cols[m]=&empty;x[m]=0;
 for(int s=0;s<S;s++){
    for(int k=0;k<m;k++){
       int w=0,z=0;
       for(int r=0;r<g;r++){
          w|=((input[s*g+r]>>order[k])&1)<<r;
          if(forced)z|=((forced[s*g+r]>>order[k])&1)<<r;
       }
       cols[k]=&v[(k/d)*(g+1)+__builtin_popcount(w)];x[k]=ix[w];y[k]=z;
    }
    auto init=cols[0]->v.data()+cols[0]->n*x[0];
    for(int i=0;i<cols[0]->n;i++)psi[i]=init[i];
    double prob=1.;
    for(int k=0;k<m;k++){
        auto& B=*cols[k];auto& N=*cols[k+1];
        int n=B.n,h=N.n,j=0;
        if(forced){
            j=ix[y[k]];
            if(__builtin_popcount(y[k])!=__builtin_popcount(B.words[0])){prob=0;break;}
        }
        if(mode==2||mode==3){
            const double* w=B.mid.data()+x[k]*n;
            if(!forced)j=rng.cdf(w,n);
            else prob*=w[j]-(j?w[j-1]:0.);
        }else{
            if(!forced){
                // Auxiliary hidden index chosen from the next untouched column, for this draw only.
                int z=N.words[rng.cdf(N.cdf.data()+x[k+1]*h,h)];
                for(int i=0;i<n;i++)buf[i]=psi[i]*phase[B.words[i]&z];
                double ran=rng();
                for(j=0;j<n-1;j++){
                    auto w=B.v.data()+j*n;T sum=0;
                    for(int i=0;i<n;i++)sum+=w[i]*buf[i];
                    ran-=norm2(sum);if(ran<0.)break;
                }
            }
            auto w=B.v.data()+j*n;
            for(int i=0;i<n;i++)buf[i]=psi[i]*w[i];
            // Retain *all* next-column components in the conditional state.
            double norm=0;
            for(int l=0;l<h;l++){
                int val=N.words[l];T sum=0;
                for(int i=0;i<n;i++)sum+=buf[i]*phase[val&B.words[i]];
                A[l]=sum*N.v[x[k+1]*h+l];norm+=norm2(A[l]);
            }
            if(forced)prob*=norm;
            if(norm<=0){prob=0.;if(!forced){output[0]=-1;return;}break;}
            double inv=1/std::sqrt(norm);
            for(int l=0;l<h;l++)psi[l]=A[l]*inv;
        }
        out[k]=B.words[j];
    }
    if(forced)mass[s]=prob;
    else for(int r=0;r<g;r++){
        int z=0;for(int k=0;k<m;k++)z|=((out[k]>>r)&1)<<order[k];output[s*g+r]=z;
    }
 }
}
// Permutation baselines with matched observations. Pair swaps, Bernoulli subset
// cyclic shift, random subset permutation, and a classical exchange walk.
void classic(int m,int b,int g,double a,double u,int mode,int S,const int* X,int* O,uint64_t seed){
 RNG rng(seed);std::copy_n(X,g*S,O);I chosen(g);V w(m);
 for(int j=0;j<m;j++)w[j]=a*std::exp2(-u*(j%b));
 for(int s=0;s<S;s++){
    int *v=O+g*s;
    for(int j=0;j<m;j++){
        auto flip=[&](int i,int k){int z=(v[i]^v[k])&(1<<j);v[i]^=z;v[k]^=z;};
        if(mode==4){for(int i=0;i+1<g;i+=2)if(rng()<w[j])flip(i,i+1);}
        if(mode==5){if(rng()<w[j])for(int i=g-1;i>0;i--)flip(i,int(rng()*(i+1)));}
        if(mode==6){for(int k=0;k<2*(g-1);k++){int i=std::min(k,2*g-3-k);if(rng()<w[j])flip(i,i+1);}}
    }
 }
}
extern "C" void group(int m,int b,int g,double a,double u,int mode,int S,const int* X,int* O,uint64_t seed,const int* forced,double* mass){
 if(mode>=4)classic(m,b,g,a,u,mode,S,X,O,seed);
 else if(mode==1)sample<C>(m,b,g,a,u,mode,S,X,O,seed,forced,mass);
 else sample<double>(m,b,g,a,u,mode,S,X,O,seed,forced,mass);
}
