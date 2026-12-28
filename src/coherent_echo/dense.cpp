// Exact floating-point validation for large full grids. No tensor truncation.
#include <complex>
#include <vector>
#include <cmath>
using Z=std::complex<double>;
extern "C" void evolve_dense(int D,const Z* v,int L,const int* p,const double* t,Z* M){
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
}
extern "C" void decode(int m, int bits, const Z* T, double* q) {
  const int D=1<<m, lo=(D-1)/((1<<bits)-1), hi=lo<<(bits-1), mask=D-1-hi;
  // Parallel modular addition in independent bits-wide fields.
  for (int a=0;a<D;a++){
    for(int b=0;b<D;b++) {
      int x=((a&mask)+(b&mask))^((a^b)&hi);
      q[x]+=std::norm(T[(size_t)a*D+b]);
    }
  }
}
// Forward compilation of the path-selective inverse.
extern "C" void evolve_protected(int D,const Z* v,int L,const int* p,const double* t,const unsigned char* r,Z* M){
 for(int i=0;i<D;i++) for(int j=0;j<D;j++) M[(size_t)i*D+j]=v[i]*v[j];
 for(int k=0;k<L;k++,p+=D,r+=D){
  Z b=(1.-std::exp(Z(0.,-t[k])))*.5;
  for(int i=0;i<D;i++) if(!r[i] && i<p[i]){
   Z *x=&M[(size_t)i*D],*y=&M[(size_t)p[i]*D];
   for(int j=0;j<D;j++) if(!r[j] && i!=j) {
    Z z=b*(y[p[j]]-x[j]);x[j]+=z;y[p[j]]-=z;
   }
  }
 }
}
