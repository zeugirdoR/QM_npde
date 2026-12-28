// Exact floating-point validation for large full grids. No tensor truncation.
#include <complex>
#include <vector>
#include <cmath>
using Z=std::complex<double>;
extern "C" void evolve_dense(int D,const Z* v,int L,const int* p,const double* t,double* q,Z* g){
 std::vector<Z> M((size_t)D*D);
 for(int i=0;i<D;i++) for(int j=0;j<D;j++) M[(size_t)i*D+j]=v[i]*v[j];
 for(int k=0;k<L;k++,p+=D){
  Z b=(1.-std::exp(Z(0.,-t[k])))*.5;
  for(int i=0;i<D;i++) if(i<p[i]){
   Z *x=&M[(size_t)i*D],*y=&M[(size_t)p[i]*D];
   for(int j=0;j<D;j++){
    Z z=b*(y[p[j]]-x[j]);
    x[j]+=z;y[p[j]]-=z;
   }
   x[i]=v[i]*v[i];y[p[i]]=v[p[i]]*v[p[i]];
  }
 }
 Z a=0;double nu=0;
 for(int i=0;i<D;i++){
  Z u=0;double r=0;const Z *x=&M[(size_t)i*D];
  for(int j=0;j<D;j++){u+=x[j]*std::conj(v[j]);r+=std::norm(x[j]);}
  g[i]=u;nu+=std::norm(u);a+=std::conj(v[i])*u;q[i]=r;
 }
 for(int i=0;i<D;i++){
  Z w=0; const Z *x=&M[(size_t)i*D];
  for(int j=0;j<D;j++) w+=x[j]*std::conj(g[j]);
  q[i]+=4*(std::norm(v[i])*nu-std::real(std::conj(v[i])*w));
 }
 for(int i=0;i<D;i++)g[i]=2.*v[i]*a-g[i];
}
