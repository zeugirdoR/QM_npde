// Apply the actual two-level data rotations to a compressed {vacuum,cells} vector.
#include <cmath>
#include <vector>
#include <cstdint>
extern "C" double stream(long long N,long long M,const int64_t* ids,double* v) {
  double r=1.0;
  std::vector<long long> counts(M,0);
  for (long long i=0;i<N;i++) {
    auto x=ids[i]; auto c=counts[x]++; auto u=N-i;
    double t=std::atan2(std::sqrt(c+1.),std::sqrt(u-1.))-std::atan2(std::sqrt(double(c)),std::sqrt(double(u)));
    double a=std::cos(t),b=std::sin(t),old=v[x];
    v[x]=b*r+a*old;
    r=a*r-b*old;
  }
  return r;
}
