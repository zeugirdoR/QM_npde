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
C brute(const VC&A,vector<int> s,int n){if(s.empty())return 1;int a=s.back();s.pop_back();C r=0;for(size_t k=0;k<s.size();k++){auto t=s;t.erase(t.begin()+k);r+=A[a*n+s[k]]*brute(A,t,n);}return r;}
int main(int ac,char**av){ int n=atoi(av[1]),R=atoi(av[2]),seed=atoi(av[3]);bool perm=atoi(av[4]);
  { // self-test against direct enumeration, n=7
    int k=7;mt19937 g(1);normal_distribution<> z;VC A(49);V X(k);for(auto&x:X)x=z(g);for(int i=0;i<k;i++)for(int j=0;j<k;j++)A[i*k+j]=exp(-(X[i]-X[j])*(X[i]-X[j])/(2.*polar(.5,.8)));
    VC H,M;hafs(A,k,H,0);double e=0;for(int i=0;i<k;i++){vector<int>s;for(int j=0;j<k;j++)if(j!=i)s.push_back(j);e=max(e,abs(brute(A,s,k)-H[127^(1<<i)]));}
    minors(A,k,M);double e2=0;for(int r=0;r<k;r++)for(int c=0;c<k;c++){vector<int>rs,cs;for(int j=0;j<k;j++){if(j!=r)rs.push_back(j);if(j!=c)cs.push_back(j);}C t=0;do{C p=1;for(int a=0;a<k-1;a++)p*=rs[a]==cs[a]?C(0):A[rs[a]*k+cs[a]];t+=p;}while(next_permutation(cs.begin(),cs.end()));e2=max(e2,abs(t-M[r*k+c]));}
    printf("self-test: hafnian error %.1e, permanent-minor error %.1e\n",e,e2);}
  V ms;for(int i=0;i<12;i++)ms.push_back(.08*pow(3/.08,i/11.));V ts={0,.4,.8,1.2};int NS=48; V hs;for(int i=0;i<12;i++)hs.push_back(.15*pow(1.2/.15,i/11.));
  const int E=4; const char*EN[E]={"simple squared","pairings","singles+pairs","all loops"};
  for(auto&L:LAWS){ if(ac>5&&&L-LAWS!=atoi(av[5]))continue; V f(GX);for(int g=0;g<GX;g++)for(size_t k=0;k<L.w.size();k++)f[g]+=L.w[k]*gs(LO+g*DX,L.m[k],L.v[k]);
    vector<V> ER(E,V(R*NS,0)),SC(E,V(R*NS,0));V KO(R*12),KL(R),NG(R),TOP(R*NS),OUT(R*NS);
    #pragma omp parallel for schedule(dynamic)
    for(int rep=0;rep<R;rep++){ mt19937_64 rg(seed*1000003ull+rep*7919ull);uniform_real_distribution<>u;normal_distribution<>z;V X(n);
      for(auto&x:X){double q=u(rg);size_t k=0;while(k+1<L.w.size()&&q>L.w[k]){q-=L.w[k];k++;}x=L.m[k]+sqrt(L.v[k])*z(rg);}
      double mu=0,v=0;for(double x:X)mu+=x/n;for(double x:X)v+=(x-mu)*(x-mu)/n; int far=0;for(int i=0;i<n;i++)if(fabs(X[i]-mu)>fabs(X[far]-mu))far=i;
      V p(GX);for(int g=0;g<GX;g++)p[g]=gs(LO+g*DX,mu,v);NG[rep]=hell(p,f);
      double bl=-1e300;for(int a=0;a<12;a++){double h2=hs[a]*hs[a],l=0;for(int g=0;g<GX;g++){p[g]=0;for(double x:X)p[g]+=gs(LO+g*DX,x,h2);}KO[rep*12+a]=hell(p,f);for(int i=0;i<n;i++){double t=0;for(int j=0;j<n;j++)if(j!=i)t+=gs(X[i],X[j],h2);l+=log(t+1e-300);}if(l>bl){bl=l;KL[rep]=KO[rep*12+a];}}
      for(int a=0;a<12;a++)for(int b=0;b<4;b++){int q=a*4+b,ix=rep*NS+q;double m=ms[a]*v;C s=polar(m,ts[b]);VC A(n*n);V G(n*n);
        for(int i=0;i<n;i++)for(int j=0;j<n;j++){double d=X[i]-X[j];A[i*n+j]=exp(-d*d/(2.*s));G[i*n+j]=exp(-d*d/(4*m*cos(ts[b])));}
        VC H,Z;hafs(A,n,H,0);hafs(A,n,Z,1);unsigned U=(1u<<n)-1;VC K(GX*n);for(int g=0;g<GX;g++)for(int i=0;i<n;i++){double d=LO+g*DX-X[i];K[g*n+i]=exp(-d*d/(2.*s));}
        for(int e=0;e<3;e++){VC c(n);for(int i=0;i<n;i++)c[i]=e==0?C(1):e==1?H[U^(1u<<i)]:Z[U^(1u<<i)];
          for(int g=0;g<GX;g++){C t=0;for(int i=0;i<n;i++)t+=c[i]*K[g*n+i];p[g]=norm(t);}ER[e][ix]=hell(p,f);
          if(e==1){double w=0;for(auto&y:c)w+=abs(y);OUT[ix]=n*abs(c[far])/w;}
          double l=0;for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(i!=j){unsigned T=U^(1u<<i)^(1u<<j);VC d(n,0);for(int k=0;k<n;k++)if(T>>k&1)d[k]=e==0?C(1):e==1?H[T^(1u<<k)]:Z[T^(1u<<k)];
            C t=0;double N=0;for(int k=0;k<n;k++)if(T>>k&1){t+=d[k]*A[k*n+i];for(int r=0;r<k;r++)N+=2*G[k*n+r]*(d[k]*conj(d[r])).real();N+=norm(d[k]);}l+=log(max(norm(t),1e-300)/(N*sqrt(M_PI*m/cos(ts[b]))));}
          SC[e][ix]=l;}
        if(perm){VC M;minors(A,n,M);for(int g=0;g<GX;g++){C t=0;for(int i=0;i<n;i++){C y=0;for(int j=0;j<n;j++)y+=M[i*n+j]*K[g*n+j];t+=y*K[g*n+i];}p[g]=norm(t);}ER[3][ix]=hell(p,f);}
      }}
    auto ms2=[&](const V&d){double a=0,b=0;for(double y:d)a+=y/R;for(double y:d)b+=(y-a)*(y-a);return make_pair(a,sqrt(b/(R-1.)/R));};
    V ko(R);int bk=0;double bv=1e9;for(int a=0;a<12;a++){double t=0;for(int r=0;r<R;r++)t+=KO[r*12+a]/R;if(t<bv)bv=t,bk=a;}
    printf("\n== %s, n=%d training points, %d repeats (Hellinger^2 x1000, lower is better)\n  kernel average: hindsight %.2f, from data %.2f+-%.2f | fitted Gaussian %.2f+-%.2f\n",L.n,n,R,bv,ms2(KL).first,ms2(KL).second,ms2(NG).first,ms2(NG).second);
    V refO,refD,refR; for(int e=0;e<(perm?4:3);e++)for(int real=1;real>=0;real--){int bq=0;double be=1e9;for(int q=0;q<NS;q++){if(real&&q%4)continue;double t=0;for(int r=0;r<R;r++)t+=ER[e][r*NS+q]/R;if(t<be)be=t,bq=q;}
        V o(R),d(R);for(int r=0;r<R;r++){o[r]=ER[e][r*NS+bq];int k=0;for(int q=0;q<NS;q++)if((!real||q%4==0)&&SC[e][r*NS+q]>SC[e][r*NS+k])k=q;d[r]=ER[e][r*NS+k];}
        static V R0[2],D0[2];if(e==0){R0[real]=o;D0[real]=d;}V x(R),y(R);for(int r=0;r<R;r++)x[r]=o[r]-R0[real][r],y[r]=d[r]-D0[real][r];auto a=ms2(o),b=ms2(d),c=ms2(x),g=ms2(y);
        printf("  %-14s %-7s hindsight %6.2f+-%.2f (width %.2f, phase %.1f)",EN[e],real?"real":"complex",a.first,a.second,ms[bq/4],ts[bq%4]);if(e)printf(" vs simple %+6.2f+-%.2f",c.first,c.second);
        if(e<3){printf(" | from data %6.2f+-%.2f",b.first,b.second);if(e)printf(" vs simple %+6.2f+-%.2f",g.first,g.second);V w(R),t(R);for(int r=0;r<R;r++)w[r]=d[r]-KL[r],t[r]=d[r]-NG[r];auto k1=ms2(w),k2=ms2(t);printf(" vs kernel %+6.2f+-%.2f vs fitted %+6.2f+-%.2f",k1.first,k1.second,k2.first,k2.second);}puts("");}
    printf("  weight pairings give the most extreme point, relative to average, real kernel, by width:");for(int a=0;a<12;a+=2){V t(R);for(int r=0;r<R;r++)t[r]=OUT[r*NS+a*4];printf(" %.2f:%.2f",ms[a],ms2(t).first);}puts("");fflush(stdout);}
}
