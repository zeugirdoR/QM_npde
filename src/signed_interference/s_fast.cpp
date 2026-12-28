#include <cmath>
#include <algorithm>
extern "C" void simulate(int n,int r,int E,const int* ij,const double* a,double x,int deph,double* probs) {
    int D=1<<n;
    double z=std::sqrt((1-x)*(1+x));
    for(int k=0;k<r;k++) {
        double* v=probs+k*D;
        std::fill(v,v+D,0.);v[0]=1.;
        for(int e=0;e<E;e++) {
            int i=1<<ij[2*e],j=1<<ij[2*e+1];
            double c=std::cos(a[k*E+e]),s=std::sin(a[k*E+e]);
            for(int h=0;h<D;h+=2*j)for(int u=h;u<h+j;u+=2*i){
                for(int l=u;l<u+i;l++){
                    double t=v[l],q=v[l+i+j],w=v[l+j],p=v[l+i];
                    if(deph){
                        v[l]=c*c*t+s*s*q;v[l+i+j]=s*s*t+c*c*q;
                        v[l+j]=c*c*w+s*s*p;v[l+i]=s*s*w+c*c*p;
                    }else{
                        v[l]=c*t-s*q;v[l+i+j]=s*t+c*q;
                        v[l+j]=c*w-s*p;v[l+i]=s*w+c*p;
                    }
                }
            }
        }
        const double c=deph?(1+x)/2:std::sqrt((1+x)/2);
        const double s=deph?(1-x)/2:std::sqrt((1-x)/2);
        for(int i=1;i<D;i*=2)for(int h=0;h<D;h+=2*i)for(int l=h;l<h+i;l++) {
            double u=v[l],w=v[l+i];v[l]=c*u+s*w;v[l+i]=s*u+(deph?c:-c)*w;
        }
        if(!deph)for(int l=0;l<D;l++)v[l]*=v[l];
    }
}
