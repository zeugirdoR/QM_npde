// n x mean H^2 and MISE with no tuning: squared kernel s = sample variance x e^{i theta}. KDE and Gaussian-start kernel: best fixed width in hindsight. Densities: Gaussian, standardized gamma.
#include <bits/stdc++.h>
using namespace std; typedef vector<double> V; const int G=281; const double LO=-7,D=.05; double ph(double x,double m,double v){return exp(-(x-m)*(x-m)/(2*v))/sqrt(2*M_PI*v);}
int main(int ac,char**av){double sk=atof(av[1]);int seed=atoi(av[2]);V f(G);double k=sk>0?4/(sk*sk):0;for(int g=0;g<G;g++){double x=LO+g*D;if(sk==0)f[g]=ph(x,0,1);else{double y=k+x*sqrt(k);f[g]=y>0?exp((k-1)*log(y)-y-lgamma(k)+.5*log(k)):0;}}
 V hs;for(int i=0;i<14;i++)hs.push_back(.12*pow(1.4/.12,i/13.));V th={0,.6};
 for(int a=3;a<ac;a++){int n=atoi(av[a]),R=n<=200?6000:n<=1000?2000:600;const int Q=33;V S(Q,0),S2(Q,0),M(Q,0),X1(1,0);vector<V> all(Q,V(R));
  #pragma omp parallel for schedule(dynamic)
  for(int r=0;r<R;r++){mt19937_64 rg(seed*1000003ull+r*7919ull+n);normal_distribution<> z;gamma_distribution<> ga(k>0?k:1);V X(n);for(auto&x:X)x=sk==0?z(rg):(ga(rg)-k)/sqrt(k);double mu=0,v=0;for(double x:X)mu+=x/n;for(double x:X)v+=(x-mu)*(x-mu)/n;
   vector<V> P(Q,V(G));for(int g=0;g<G;g++){double x=LO+g*D;P[0][g]=ph(x,mu,v);for(int j=0;j<2;j++){double cr=cos(th[j])/v,ci=-sin(th[j])/v,re=0,im=0;for(double y:X){double d=(x-y)*(x-y)/2,e=exp(-d*cr);re+=e*cos(d*ci);im-=e*sin(d*ci);}P[1+j][g]=re*re+im*im;}
     if(n<=1000)for(int h=0;h<14;h++){double s=0,t=0,h2=hs[h]*hs[h];for(double y:X){double e=exp(-(x-y)*(x-y)/(2*h2));s+=e;t+=e*exp((y-mu)*(y-mu)/(2*v));}P[3+h][g]=s;P[17+h][g]=t*exp(-(x-mu)*(x-mu)/(2*v));}}
   for(int q=0;q<Q-2;q++){double Z=0,H=0;for(double y:P[q])Z+=y*D;if(Z<=0){continue;}for(int g=0;g<G;g++)H+=sqrt(P[q][g]/Z*f[g])*D;all[q][r]=1-H;}}
  auto st=[&](int q){double a=0,b=0;for(double y:all[q])a+=y/R;for(double y:all[q])b+=(y-a)*(y-a);return make_pair(n*a,n*sqrt(b/(R-1.)/R));};auto best=[&](int o){int b=o;for(int q=o;q<o+14;q++)if(st(q).first<st(b).first)b=q;return st(b);};
  printf("skew %.2f n=%5d  n*H2: fitted %.4f+-%.4f  squared real %.4f+-%.4f  squared complex(.6) %.4f+-%.4f",sk,n,st(0).first,st(0).second,st(1).first,st(1).second,st(2).first,st(2).second);if(n<=1000)printf("  best kernel %.4f+-%.4f  best Gaussian-start %.4f+-%.4f",best(3).first,best(3).second,best(17).first,best(17).second);puts("");fflush(stdout);}
}
