// Exact conditional sampling, all measured records retained, floating point arithmetic.
#include <complex>
#include <random>
#include <cstdint>
#include <vector>
#include <cmath>
using namespace std;
using Z=complex<double>;
struct Pure{Z a,b;};
struct RNG{mt19937_64 r; RNG(uint64_t seed):r(seed){} double u(){return (r()>>11)*0x1.0p-53;}};
struct Gate {
 Z w,c,s;
 Gate(double g,double d):w(polar(1.,-d/2)),c(conj(w)*cos(g)),s(conj(w)*Z(0.,-sin(g))){}
 void apply(Z*v,int n,int a,int b)const {
    for(int i=0;i<n;++i)if(!(i&(a|b))){
        v[i]*=w;v[i|a|b]*=w;
        Z h=v[i|a],k=v[i|b];v[i|a]=c*h+s*k;v[i|b]=c*k+s*h;
    }
 }
};
void merge_sites(vector<Pure>&v,vector<int>&b,int start,int step,int num,const Gate&G,RNG&rng){
 Z h[16];h[0]=1.;
 for(int t=0;t<num;++t){
    Pure p=v[start+step*t];int k=1<<t;
    for(int j=0;j<k;j++){h[k+j]=h[j]*p.b;h[j]*=p.a;}
 }
 int N=1<<num;G.apply(h,N,1,2);
 if(num==4)G.apply(h,N,4,8);
 if(num>=3)G.apply(h,N,1,4);
 if(num==4)G.apply(h,N,2,8);
 double s=0.,p[8];
 for(int j=0;j<N/2;j++){s+=norm(h[2*j])+norm(h[2*j+1]);p[j]=s;}
 double u=rng.u()*s;int j=0;while(j<N/2-1 && u>=p[j])++j;
 for(int k=1;k<num;k++)b[start+k*step]=(j>>(k-1))&1;
 double scale=1./sqrt(norm(h[2*j])+norm(h[2*j+1]));
 v[start]={h[2*j]*scale,h[2*j+1]*scale};
}
extern "C" void draw(int m,const double*x,double g,double d,double lam,int S,int kind,int layout,uint64_t sd,double*out,unsigned char*words){
 RNG rng(sd);Gate G(g,d);vector<Pure>site(m*2),v(m);vector<double>pa(m);vector<int>a(m),b(m);
 double swap_prob=sin(g)*sin(g);
 for(int arm=0;arm<2;arm++){
    for(int j=0;j<m;j++){
       double u=sin(x[2*j+arm]);pa[j]=(1.-u)/2;
       double h=acos(-1.)/4.-x[2*j+1-arm]/2;Z ph=polar(1.,lam*u*u);
       site[2*j]={cos(h),ph*sin(h)};site[2*j+1]={sin(h),ph*cos(h)};
    }
    for(int shot=arm*S/2;shot<(arm+1)*S/2;shot++){
       for(int j=0;j<m;j++){a[j]=rng.u()<pa[j];v[j]=site[2*j+a[j]];}
       if(kind==0){
          int radix=layout==0?4:2;
          for(int q=1;q<m;q*=radix)for(int i=0;i+q<m;i+=radix*q){
             int num=min(radix,(m-i+q-1)/q);
             merge_sites(v,b,i,q,num,G,rng);
          }
          b[0]=rng.u()<norm(v[0].b);
       }else{
          if(kind==2){ // Z dephase after first interaction layer, then before every later layer.
             for(int i=0;i+1<m;i+=2){
                merge_sites(v,b,i,1,2,G,rng);b[i]=rng.u()<norm(v[i].b);
             }
             if(m%2)b[m-1]=rng.u()<norm(v[m-1].b);
          }else for(int i=0;i<m;i++)b[i]=rng.u()<norm(v[i].b);
          if(kind!=3)for(int q=(kind==2?2:1),t=(kind==2?1:0);q<m;q*=2,t++){
             int step=layout==1?q:(layout==2?1:(t%2?q/2:q));
             for(int i=0;i+q<m;i+=step)if(!(i&q)&&rng.u()<swap_prob)swap(b[i],b[i+q]);
          }
       }
       for(int i=0;i<m;i++){out[i]+=1-2*b[i];if(words)words[shot*m+i]=a[i]+2*b[i];}
    }
 }
 for(int i=0;i<m;i++)out[i]/=S;
}
// Euclidean projection of k*z on {0<=h<=1, sum h=m*rho}.
// Shift is the multiplier. Bracket crossed kinks when Newton leaves the interval.
extern "C" void cap(int m,int K,const double*z,const double*rho,const double*gain,double*out){
 double mu=0.,lo=z[0],hi=z[0];
 for(int i=0;i<m;i++){mu+=z[i];lo=min(lo,z[i]);hi=max(hi,z[i]);}
 mu/=m;
 for(int j=0;j<K;j++){
    double k=gain[j],a=-k*hi,b=1-k*lo,h=rho[j]-k*mu,tar=m*rho[j];
    for(int it=0;it<100;it++){
       double s=0;int free=0;
       for(int i=0;i<m;i++){double v=h+k*z[i];free+=(v>0 && v<1);s+=min(1.,max(0.,v));}
       if(abs(s-tar)<2e-13*m)break;
       if(s>tar)b=h;else a=h;
       double next=free?h+(tar-s)/free:a;
       h=next>a&&next<b?next:(a+b)*.5;
    }
    for(int i=0;i<m;i++)out[j*m+i]=min(1.,max(0.,h+k*z[i]));
 }
}
// Dense validation only: conditional butterfly evolution at small width.
extern "C" void dense(int m,const double*x,double g,double d,double lam,int S,uint64_t sd,double*out,unsigned char*words){
 if(m>16 || m<2)return;
 int N=1<<m;RNG rng(sd);Gate G(g,d);vector<Pure>site(m*2);vector<Z>v(N);vector<double>pa(m);vector<int>a(m);
 for(int arm=0;arm<2;arm++){
    for(int j=0;j<m;j++){
       double u=sin(x[2*j+arm]);pa[j]=(1.-u)/2;
       double h=acos(-1.)/4.-x[2*j+1-arm]/2;Z ph=polar(1.,lam*u*u);
       site[2*j]={cos(h),ph*sin(h)};site[2*j+1]={sin(h),ph*cos(h)};
    }
    for(int shot=arm*S/2;shot<(arm+1)*S/2;shot++){
       v[0]=1.;
       for(int j=0;j<m;j++){
         a[j]=rng.u()<pa[j];Pure P=site[2*j+a[j]];int step=1<<j;
         for(int k=0;k<step;k++){v[step+k]=v[k]*P.b;v[k]*=P.a;}
       }
       for(int q=1;q<m;q*=2)for(int i=0;i+q<m;i++)if(!(i&q))G.apply(v.data(),N,1<<i,1<<(i+q));
       double t=rng.u();int k=0;
       for(;k<N-1;k++){t-=norm(v[k]);if(t<=0)break;}
       for(int i=0;i<m;i++){int h=(k>>i)&1;out[i]+=1-2*h;if(words)words[shot*m+i]=a[i]+2*h;}
    }
 }
 for(int i=0;i<m;i++)out[i]/=S;
}
