// QM pairing estimator of physics/9712041 (Sec. 3, "QM"): p(x|X) ∝ |haf A(x)|^2, A(u)=exp(-u^2/2s), s=m v e^{it}, v = sample variance.
// haf A(x) = sum_i c_i A(x-X_i), c_i = haf(X without i). Compared with c_i = 1 (simple squared kernel).
// RULE fixed before running: pairing "wins" a law if mean(pairing - simple) < -3 s.e. with the same way of choosing settings
// (a) best fixed setting in hindsight for each, (b) settings chosen from the data by leave-two-out likelihood for each.
// Also: singles+pairs (parity repaired), and |permanent|^2 (all loops), hindsight only.
#include <bits/stdc++.h>
using namespace std; typedef complex<double> C; typedef vector<double> V; typedef vector<C> VC;
const int GX=361; const double LO=-9,DX=.05;
double gs(double x,double m,double v){return exp(-(x-m)*(x-m)/(2*v))/sqrt(2*M_PI*v);}
struct Law{const char*n;V w,m,v;}; 
Law LAWS[4]={{"gaussian",{1},{0},{1}},{"near: slight skew",{.8,.2},{-.2,.8},{.85,.85}},{"near: heavy tail",{.8,.2},{0,0},{.8,1.8}},{"far: two bumps",{.5,.5},{-1.5,1.5},{.36,.36}}};
void hafs(const VC&A,int n,VC&H,double single){ // H[mask]: sum over matchings of mask; single=0 perfect, 1 allows singles
  H.assign(1u<<n,0);H[0]=1; for(unsigned S=1;S<(1u<<n);S++){ if(single==0&&(__builtin_popcount(S)&1))continue; int a=31-__builtin_clz(S);unsigned R=S^(1u<<a);
    double re=single*H[R].real(),im=single*H[R].imag(); for(unsigned q=R;q;q&=q-1){int b=__builtin_ctz(q);const C&x=A[a*n+b],&y=H[R^(1u<<b)];re+=x.real()*y.real()-x.imag()*y.imag();im+=x.real()*y.imag()+x.imag()*y.real();} H[S]=C(re,im);} }
void minors(const VC&A,int n,VC&M){ // M[r*n+c]: permanent of zero-diagonal A without row r, column c
  VC F(1u<<n,0),B(1u<<n,0);F[0]=B[0]=1; for(unsigned S=1;S<(1u<<n);S++){int k=__builtin_popcount(S);C f=0,b=0;for(unsigned q=S;q;q&=q-1){int c=__builtin_ctz(q);if(c!=k-1)f+=A[(k-1)*n+c]*F[S^(1u<<c)];if(c!=n-k)b+=A[(n-k)*n+c]*B[S^(1u<<c)];}F[S]=f;B[S]=b;}
  M.assign(n*n,0);unsigned U=(1u<<n)-1; for(unsigned S=0;S<U;S++){int r=__builtin_popcount(S);for(unsigned q=U^S;q;q&=q-1){int c=__builtin_ctz(q);M[r*n+c]+=F[S]*B[(U^S)^(1u<<c)];}} }
double hell(V p,const V&f){double Z=0,h=0;for(double q:p)Z+=q;Z*=DX;for(int g=0;g<GX;g++)h+=sqrt(p[g]/Z*f[g]);return 1e3*(1-h*DX);}

int main(int ac,char**av){int n=atoi(av[1]),R=atoi(av[2]),seed=atoi(av[3]);V ms;for(int i=0;i<12;i++)ms.push_back(.15*pow(12/.15,i/11.));V ts={0,.4,.8,1.2};const int NS=48;
 for(auto&L:LAWS){V f(GX);for(int g=0;g<GX;g++)for(size_t k=0;k<L.w.size();k++)f[g]+=L.w[k]*gs(LO+g*DX,L.m[k],L.v[k]);
  vector<V> ER(2,V(R*NS)),SC(2,V(R*NS));V NG(R);
  #pragma omp parallel for schedule(dynamic)
  for(int rep=0;rep<R;rep++){mt19937_64 rg(seed*1000003ull+rep*7919ull);uniform_real_distribution<>u;normal_distribution<>z;V X(n);
   for(auto&x:X){double q=u(rg);size_t k=0;while(k+1<L.w.size()&&q>L.w[k]){q-=L.w[k];k++;}x=L.m[k]+sqrt(L.v[k])*z(rg);}
   double mu=0,v=0;for(double x:X)mu+=x/n;for(double x:X)v+=(x-mu)*(x-mu)/n;V p(GX);for(int g=0;g<GX;g++)p[g]=gs(LO+g*DX,mu,v);NG[rep]=hell(p,f);
   for(int q=0;q<NS;q++){C s=polar(ms[q/4]*v,ts[q%4]);int ix=rep*NS+q;
    auto amp=[&](const V&Y,bool loops,double at,C&val,V&dens){int k=Y.size();VC M;if(loops){VC A(k*k);for(int i=0;i<k;i++)for(int j=0;j<k;j++){double d=Y[i]-Y[j];A[i*k+j]=exp(-d*d/(2.*s));}minors(A,k,M);}
      double Z=0;VC a(k);for(int g=-1;g<GX;g++){double x=g<0?at:LO+g*DX;for(int i=0;i<k;i++){double d=x-Y[i];a[i]=exp(-d*d/(2.*s));}C t=0;if(loops)for(int i=0;i<k;i++){C y=0;for(int j=0;j<k;j++)y+=M[i*k+j]*a[j];t+=y*a[i];}else for(auto&y:a)t+=y;if(g<0)val=t;else{dens[g]=norm(t);Z+=dens[g]*DX;}}return Z;};
    for(int e=0;e<2;e++){C w;V d(GX);amp(X,e,0,w,d);ER[e][ix]=hell(d,f);double l=0;for(int i=0;i<n;i++){V Y;for(int j=0;j<n;j++)if(j!=i)Y.push_back(X[j]);double Z=amp(Y,e,X[i],w,d);l+=log(max(norm(w),1e-300)/Z);}SC[e][ix]=l;}}}
  auto st=[&](const V&d){double a=0,b=0;for(double y:d)a+=y/R;for(double y:d)b+=(y-a)*(y-a);return make_pair(a,sqrt(b/(R-1.)/R));};
  printf("== %s n=%d R=%d fitted Gaussian %.2f+-%.2f\n",L.n,n,R,st(NG).first,st(NG).second);V o0[2],d0[2];
  for(int e=0;e<2;e++)for(int real=1;real>=0;real--){int bq=0;double be=1e9;for(int q=0;q<NS;q++){if(real&&q%4)continue;double t=0;for(int r=0;r<R;r++)t+=ER[e][r*NS+q]/R;if(t<be)be=t,bq=q;}V o(R),d(R),x(R),y(R),k3(R);for(int r=0;r<R;r++){o[r]=ER[e][r*NS+bq];int k=0;for(int q=0;q<NS;q++)if((!real||q%4==0)&&SC[e][r*NS+q]>SC[e][r*NS+k])k=q;d[r]=ER[e][r*NS+k];}
   if(!e)o0[real]=o,d0[real]=d;for(int r=0;r<R;r++)x[r]=o[r]-o0[real][r],y[r]=d[r]-d0[real][r],k3[r]=d[r]-NG[r];
   printf("  %-14s %-7s hindsight %6.2f+-%.2f (width %.2f phase %.1f) vs simple %+.2f+-%.2f | from data %6.2f+-%.2f vs simple %+.2f+-%.2f vs fitted %+.2f+-%.2f\n",e?"all loops":"simple squared",real?"real":"complex",st(o).first,st(o).second,ms[bq/4],ts[bq%4],st(x).first,st(x).second,st(d).first,st(d).second,st(y).first,st(y).second,st(k3).first,st(k3).second);}fflush(stdout);}
}