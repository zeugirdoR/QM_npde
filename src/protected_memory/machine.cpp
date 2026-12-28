// Exact logical evolution conditioned on independently drawn protected parities.
// An entire readout contains one parity and one X bit for each mode.
#include <complex>
#include <random>
#include <cstdint>
#include <cmath>
#include <algorithm>
using namespace std;
using C=complex<double>;
constexpr int m=5,N=1<<m;
struct RNG{
 mt19937_64 r; RNG(uint64_t s):r(s){}
 double u(){return (r()>>11)*0x1.0p-53;}
};
int sign(int z,int i){return 1-2*((z>>i)&1);}
struct Cycle{
 int L;double beta,gamma,cb,sb;C phase[24][N];int c[24];
 Cycle(int L,double b,double g):L(L),beta(b),gamma(g),cb(cos(b/2)),sb(sin(b/2)){
  for(int t=0;t<L;t++){
   c[t]=((1<<t)-1)%m;
   for(int j=0;j<N;j++){
     int h=0;for(int u=1;u<=2;u++)h+=sign(j,(c[t]+u)%m)*sign(j,(c[t]-u+m)%m);
     phase[t][j]=polar(1.,-.5*g*h);
   }
  }
 }
 void evolve(C*z){
  for(int t=0;t<L;t++){
   for(int s=1;s<N;s*=2)for(int i=0;i<N;i+=2*s)for(int j=i;j<i+s;j++){
     C x=z[j],y=z[j+s];z[j]=cb*x+C(sb*y.imag(),-sb*y.real());z[j+s]=cb*y+C(sb*x.imag(),-sb*x.real());
   }
   for(int j=0;j<N;j++)z[j]*=phase[t][j];
  }
  for(int s=1;s<N;s*=2)for(int i=0;i<N;i+=2*s)for(int j=i;j<i+s;j++){
   C x=z[j],y=z[j+s];z[j]=x+y;z[j+s]=x-y;
  }
 }
 void sample(const double*x,double*out,int shots,int mode,RNG&r,int*words,double*law){
   double prob[m],v[m][2][2],raw[m][2],zm[m][2];C z[N];double cd[N][N];bool used[N]={};
   for(int a=0;a<m;a++){
     const double A=sin(x[2*a]),B=sin(x[2*a+1]),q=cos(x[2*a])*cos(x[2*a+1]);
     prob[a]=(1.-A*B)/2;
     for(int h=0;h<2;h++){
       double den=1+(1-2*h)*A*B;
       raw[a][h]=den?min(1.,max(-1.,q/den)):0.;
       zm[a][h]=den?min(1.,max(-1.,(A+(1-2*h)*B)/den)):0.;
       for(int j=0;j<2;j++)v[a][h][j]=sqrt(max(0.,.5*(1+sign(j,0)*zm[a][h])));
     }
   }
   auto calc=[&](int p){
     z[0]=1.;
     for(int a=0;a<m;a++){
       auto w=v[a][p>>a&1];
       for(int j=0;j<(1<<a);j++){z[j+(1<<a)]=z[j]*w[1];z[j]*=w[0];}
     }
     evolve(z);used[p]=true;
   };
   if(!shots){
     for(int p=0;p<N;p++){
       double pp=1.;for(int j=0;j<m;j++)pp*=p>>j&1?prob[j]:1.-prob[j];
       calc(p);
       for(int q=0;q<N;q++){
         double f=norm(z[q])/N*pp;
         if(law)law[N*p+q]=f;
         for(int i=0;i<m;i++){
           out[i]+=sign(p,i)*f;out[m+i]+=sign(q,i)*f;out[2*m+i]+=sign(p^q,i)*f;
         }
       }
     }
     return;
   }
   double rho=sin(gamma)*sin(beta)*cos(beta)*pow(cos(beta),2*max(0,L-1));
   for(int t=0;t<shots;t++){
     int p=0,q=0;for(int i=0;i<m;i++)p|=(r.u()<prob[i])<<i;
     if(mode==0){
       if(!used[p]){
        calc(p);double s=0.;for(int j=0;j<N;j++)cd[p][j]=s+=norm(z[j])/N;cd[p][N-1]=1.;
       }
       q=upper_bound(cd[p],cd[p]+N,r.u())-cd[p];
     }else if(mode==1){
       q=r.r()&(N-1);
     }else if(mode==2){
       int b=c[L-1];q=(r.u()<.5)<<b;
       for(int d=1;d<=2;d++){
         int i=(b+d)%m,j=(b-d+m)%m;
         double u=rho*zm[i][(p>>i)&1]*zm[j][(p>>j)&1];
         double t=r.u()*4.;int k=(t>=1+2*u)+(t>=2+2*u)+(t>=3+2*u);
         q|=(k&1)<<i;q|=(k>>1)<<j;
       }
     }else{
       for(int i=0;i<m;i++)q|=(r.u()<.5*(1-raw[i][(p>>i)&1]))<<i;
     }
     int code=0;
     for(int i=0;i<m;i++){
       out[i]+=sign(p,i);out[m+i]+=sign(q,i);out[2*m+i]+=sign(q^p,i);
       code|=((p>>i&1)*2+(q>>i&1))<<(2*i);
     }
     if(words)words[t]=code;
   }
   for(int i=0;i<3*m;i++)out[i]/=shots;
 }
};
extern "C" void run(int n,const double*x,double b,double g,int L,int shots,int mode,uint64_t seed,double*out,int*words,double*law){
 Cycle cycle(L,b,g);RNG r(seed);
 for(int k=0;k<n;k++)cycle.sample(x+2*k*m,out+3*k*m,shots,mode,r,words?words+k*shots:nullptr,law?law+N*N*k:nullptr);
}

// At two rounds the physical order 0,2,-2,4,-4,... yields disjoint input
// pairs at odd/even positions and independent measurements on even/odd pairs.
// Retiring a pair leaves one two-component vector to carry to the next pair.
#include <vector>
struct Site{
 int j; double sa,sb,pr; C u[2][2];
};
extern "C" void path(int m0,const double*x,double beta,double gamma,int shots,int mode,uint64_t seed,double*out,unsigned char*words){
 RNG r(seed);double c=cos(beta/2),d=sin(beta/2);
 C rot[2]={c,C(0,-d)},phase[2]={polar(1.,-gamma/2),polar(1.,gamma/2)};
 vector<Site>A(m0);
 for(int i=0;i<m0;i++){
   Site& s=A[i];int j=(i%2?(i+1)%m0:(m0-i)%m0);s.j=j;
   s.sa=sin(x[2*j]);s.sb=sin(x[2*j+1]);s.pr=.5*(1.-s.sa*s.sb);
   for(int h=0;h<2;h++){
     double f=1.+(1-2*h)*s.sa*s.sb;
     double z=f?min(1.,max(-1.,(s.sa+(1-2*h)*s.sb)/f)):0.;
     double a=sqrt(.5*(1.+z)),b=sqrt(.5*(1.-z));
     s.u[h][0]=C(c*a,-d*b);s.u[h][1]=C(c*b,-d*a);
   }
 }
 vector<int>p(m0);C carry[2],next[2];
 for(int t=0;t<shots;t++){
   for(int i=0;i<m0;i++)p[i]=r.u()<A[i].pr;
   auto save=[&](int i,int q){int j=A[i].j,h=p[i];out[j]+=1-2*h;out[j+m0]+=1-2*q;out[j+2*m0]+=1-2*(q^h);if(words)words[t*m0+j]=q+2*h;};
   if(mode==1){for(int i=0;i<m0;i++)save(i,int(r.r()&1));continue;}
   const C *v=A[0].u[p[0]];
   for(int l=0;l<2;l++)carry[l]=rot[0]*v[l]+rot[1]*v[1-l];
   for(int i=0;i<m0-1;i+=2){
     const C *l=A[i+1].u[p[i+1]],*h=A[i+2].u[p[i+2]];
     C B[2][2],wave[4][2];
     for(int j=0;j<2;j++)for(int k=0;k<2;k++)B[j][k]=l[j]*h[k]*phase[j^k];
     for(int k=0;k<2;k++){
       C left=0,right=0;
       for(int j=0;j<2;j++){
         C u=B[j][k]*rot[0]+B[j][1-k]*rot[1];left+=rot[j]*u;right+=rot[j^1]*u;
       }
       C a=carry[0]*phase[0]*left,b=carry[1]*phase[1]*left;
       C z=carry[0]*phase[1]*right,f=carry[1]*phase[0]*right;
       wave[0][k]=a+b+z+f;wave[1][k]=a-b+z-f;wave[2][k]=a+b-z-f;wave[3][k]=a-b-z+f;
     }
     double u=4.*r.u(),w;int j=0;
     while(true){w=norm(wave[j][0])+norm(wave[j][1]);if(j==3 || u<w)break;u-=w;j++;}
     save(i,j&1);save(i+1,j>>1);double b=1./sqrt(w);
     for(int k=0;k<2;k++)carry[k]=wave[j][k]*b;
   }
   save(m0-1,int(2*r.u()>=norm(carry[0]+carry[1])));
 }
 for(int i=0;i<3*m0;i++)out[i]/=shots;
}
