#include <complex>
#include <random>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
using namespace std;
using Z=complex<double>;
struct RNG{mt19937_64 r; RNG(uint64_t seed):r(seed){} double u(){return (r()>>11)*0x1.0p-53;}};
struct Gate {
 Z w,c,s;
 Gate(double g,double d):w(polar(1.,-d/2)),c(conj(w)*cos(g)),s(conj(w)*Z(0.,-sin(g))){}
 void apply(Z*v,int n,int a,int b)const {
   for(int y=0;y<n;y+=2*b)for(int z=y;z<y+b;z+=2*a)for(int i=z;i<z+a;i++){
      v[i]*=w;v[i+a+b]*=w;
      Z h=v[i+a],k=v[i+b];v[i+a]=c*h+s*k;v[i+b]=c*k+s*h;
   }
 }
};
extern "C" void execute(int m,int B,const double*f,const double*ph,double g,double d,int R,int S,int mode,uint64_t sd,double*out,unsigned char*words){
 // mode 0 = repeated coherent, 1 = fully dephased, 2 = coherent first sweep only, 3 = no gates.
 RNG rng(sd);Gate G(g,d);double mix=sin(g)*sin(g);
 vector<Z>v(1<<B);vector<double>cdf(1<<B);vector<int>bits(B);
 for(int o=0;o<m;o+=B){
    int k=min(m-o,B),n=1<<k;
    int passes=mode==0?R:(mode==2?min(1,R):0);
    if(passes>0) {
       v[0]=1.;
       for(int i=0;i<k;i++){
          double z=clamp(f[o+i],-1.,1.);double a=sqrt((1.+z)/2);Z b=polar(sqrt((1.-z)/2),ph[o+i]);
          for(int j=0;j<(1<<i);j++){v[j+(1<<i)]=v[j]*b;v[j]*=a;}
       }
       for(int r=0;r<passes;r++)for(int q=1;q<k;q*=2)
          for(int i=0;i+q<k;i++)if(!(i&q))G.apply(v.data(),n,1<<i,1<<(i+q));
       double sum=0.;for(int i=0;i<n;i++){sum+=norm(v[i]);cdf[i]=sum;}
       if(S==0)for(int i=0;i<k;i++){
          double s=0.;int h=1<<i;
          for(int j=h;j<n;j+=2*h)s+=(cdf[j+h-1]-cdf[j-1]);
          out[o+i]=1.-2.*s/sum;
       }
    }else if(S==0)for(int i=0;i<k;i++)out[o+i]=f[o+i];
    for(int shot=0;shot<S;shot++){
       if(passes){
          int h=min(n-1,int(upper_bound(cdf.begin(),cdf.begin()+n,rng.u()*cdf[n-1])-cdf.begin()));
          for(int j=0;j<k;j++)bits[j]=(h>>j)&1;
       }else for(int j=0;j<k;j++)bits[j]=rng.u()<(1.-f[o+j])/2;
       if(mode==1||mode==2)for(int r=passes;r<R;r++)for(int q=1;q<k;q*=2)for(int i=0;i+q<k;i++)
          if(!(i&q)&&rng.u()<mix)swap(bits[i],bits[i+q]);
       for(int i=0;i<k;i++){out[o+i]+=1-2*bits[i];if(words)words[shot*m+o+i]=bits[i];}
    }
    if(!S&&(mode==1||mode==2))for(int r=passes;r<R;r++)for(int q=1;q<k;q*=2)for(int i=0;i+q<k;i++)if(!(i&q)){
       double a=mix*(out[o+i+q]-out[o+i]);out[o+i]+=a;out[o+i+q]-=a;
    }
 }
 if(S)for(int i=0;i<m;i++)out[i]/=S;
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
