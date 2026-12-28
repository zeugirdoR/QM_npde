// Moving pure-state window of no more than three pairs. An internal B outcome
// is sampled for the classical simulation and ignored by the density readout.
#include <complex>
#include <cmath>
#include <random>
#include <type_traits>
#include <cstdint>
using C=std::complex<double>;
struct Turn{double c=1,s=0;void set(double a){c=std::cos(a);s=std::sin(a);}};
template<class T> inline void rot(T* v,int n,int i,Turn a,bool back=false){
    int stride=1<<i;double c=a.c,s=back?-a.s:a.s;
    for(int k=0;k<n;k+=stride*4)for(int p=k;p<k+stride;p++){
        const T x=v[p+2*stride],y=v[p+stride];
        v[p+2*stride]=c*x-s*y;v[p+stride]=s*x+c*y;
    }
}
template<class T> inline void phase(T* v,int n,int i){
    int stride=1<<i;
    for(int k=0;k<n;k+=4*stride)for(int p=k+3*stride;p<k+4*stride;p++){
        if constexpr(std::is_same_v<T,double>)v[p]=-v[p];else v[p]=T(-v[p].imag(),v[p].real());
    }
}
template<class T> void simulate(int m,int bits,double a,double k,double u,int n,const int* X,const int* Y,int* O,uint64_t seed,const int* forced,double* mass){
    int d=m/bits;Turn same[16],cross[16];int pos[16];std::mt19937_64 rng(seed);
    for(int j=0;j<m;j++){
        pos[j]=bits*(j%d)+j/d;double angle=a*std::exp2(-u*(j/d));
        same[j].set(angle);cross[j].set(angle*k*(1.+.35*std::sin(2.*j+2.)));
    }
    for(int z=0;z<n;z++){
        int x=X[z],y=Y[z],o=0;double prob=1.;
        auto pair=[&](int j){return ((x>>pos[j])&1)+2*((y>>pos[j])&1);};
        T v[64]={};v[pair(0)+4*pair(1)]=1.;
        rot(v,16,0,same[0]);rot(v,16,2,same[1]);rot(v,16,1,cross[0]);
        for(int j=0;j<m;j++){
            int N=j+2<m?64:j+1<m?16:4;
            if(N==64){
                // Prepare the next pair and the forward edge across the second and third pair.
                int w=pair(j+2);
                for(int p=15;p>=0;p--){
                    T val=v[p];
                    if(w==0||w==3){
                        v[p]=w==0?val:0.;v[16+p]=0.;v[32+p]=0.;v[48+p]=w==3?val:0.;
                    }else{
                        Turn h=same[j+2];v[p]=v[48+p]=0.;
                        v[16+p]=(w==1?h.c:h.s)*val;v[32+p]=(w==2?h.c:-h.s)*val;
                    }
                }
                rot(v,N,3,cross[j+1]);
            }
            if(!j)phase(v,N,0);
            if(N>=16){phase(v,N,1);phase(v,N,2);rot(v,N,1,cross[j],true);}
            rot(v,N,0,same[j],true);
            double w[4]={};
            for(int p=0;p<N;p+=4)for(int h=0;h<4;h++)w[h]+=std::norm(v[p+h]);
            int r=0;
            if(forced)r=((forced[z]>>pos[j])&1)+2*((forced[z]>>(m+pos[j]))&1);
            else{
                double ran=(rng()>>11)*0x1.0p-53*(w[0]+w[1]+w[2]+w[3]);
                while(r<3&&ran>=w[r]){ran-=w[r];r++;}
                if(w[r]<=0)while(r>0&&w[r]<=0)r--;
            }
            prob*=w[r];
            if(!w[r]){prob=0.;break;}
            o|=(r&1)<<pos[j];o|=(r>>1)<<(m+pos[j]);
            if(j+1<m){
                double f=1./std::sqrt(w[r]);
                for(int p=0;p<N/4;p++)v[p]=v[4*p+r]*f;
            }
        }
        O[z]=o;if(mass)mass[z]=prob;
    }
}
extern "C" void window(int m,int b,double a,double k,double u,int phi,int n,const int* X,const int* Y,int* O,uint64_t seed,const int* forced,double* mass){
 if(phi==2)simulate<double>(m,b,a,k,u,n,X,Y,O,seed,forced,mass);
 else simulate<C>(m,b,a,k,u,n,X,Y,O,seed,forced,mass);
}
extern "C" void local(int m,int b,const double* rates,int n,const int* X,const int* Y,int* O,uint64_t seed){
 int place[16],d=m/b;std::mt19937_64 rng(seed);
 for(int j=0;j<m;j++)place[j]=b*(j%d)+j/d;
 for(int t=0;t<n;t++){
   unsigned v=0;
   for(int j=0;j<m;j++)v|=(((X[t]>>place[j])&1)+2*((Y[t]>>place[j])&1))<<(2*j+1);
   bool reverse=rng()&1;
   for(int l=0;l<2*m-1;l++){
     int i=reverse?2*m-2-l:l;unsigned bits=v>>i;
     if(((bits^(bits>>3))&1)&&(((bits>>1)^(bits>>2))&1)&&(rng()>>11)*0x1.0p-53<rates[i])v^=6u<<i;
   }
   int x=0;for(int j=0;j<m;j++)x|=((v>>(2*j+1))&1)<<place[j];O[t]=x;
 }
}
