// Two-amplitude transfer matrices, and a dyadic readout with a bounded state.
// Storage for a single density is linear in the number of explicit cells.
#include <cmath>
#include <vector>
#include <algorithm>
template<int n> struct Vec { double x[n]={}; };
template<int n> struct Mat {
    double x[n][n]={};
    Vec<n> operator()(const Vec<n>& v) const {
        Vec<n> out;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)out.x[i]+=x[i][j]*v.x[j];
        return out;
    }
    Vec<n> left(const Vec<n>& v) const {
        Vec<n> out;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)out.x[j]+=x[i][j]*v.x[i];
        return out;
    }
};
template<int n> struct Tree {
    Mat<n> T[2][2];Vec<n> L[31];
    const double *C,*S,*w;
    double *Q;
    void walk(int start,int i,double E,const Vec<n>& B,const Vec<n>& R) const {
        if(i<0){Q[start]=E;return;}
        int mid=start+(1<<i);
        double cross=0.;
        for(int z=0;z<n;z++)cross+=L[i].x[z]*B.x[z];
        for(int x=0;x<2;x++){
            double c=x?S[mid]:C[mid], u=w[mid]*(x?C[mid]:-S[mid]);
            auto a=T[x][0](B),b=T[x][1](R),s=T[x][x](R);
            for(int z=0;z<n;z++)a.x[z]=c*a.x[z]+u*b.x[z];
            walk(x?mid:start,i-1,c*c*E+u*u+2.*c*u*cross,a,s);
        }
    }
    void run(int m,const double* c,const double* s,const double* W,double* out) {
        C=c;S=s;w=W;Q=out;Vec<n> prefix,one,zero;prefix.x[0]=1.;
        for(int i=0;i<m;i++){L[i]=T[1][0].left(prefix);prefix=T[0][0].left(prefix);}
        for(int j=0;j<n;j++)one.x[j]=1.;
        walk(0,m-1,0.,zero,one);
    }
};
struct Mixer {
    double A[2][2][2][2]; // A[b,y,p,j], where j is the intermediate history bit
    Tree<4> co;Tree<2> de;
    Mixer(double beta,double delta,double gamma,double eta) {
        for(int p=0;p<2;p++){
            double c=cos(gamma+p*eta),s=sin(gamma+p*eta);
            double V[2][2]={{c,-s},{s,c}};
            double u[2]={cos(beta+p*delta),sin(beta+p*delta)};
            for(int b=0;b<2;b++)for(int y=0;y<2;y++)for(int j=0;j<2;j++)
                A[b][y][p][j]=u[j]*V[j][y]*(b&&(j!=y)?-1.:1.);
        }
        for(int b=0;b<2;b++)for(int d=0;d<2;d++)for(int y=0;y<2;y++)
        for(int p=0;p<2;p++)for(int j=0;j<2;j++){
            de.T[b][d].x[p][j]+=A[b][y][p][j]*A[d][y][p][j];
            for(int q=0;q<2;q++)for(int l=0;l<2;l++)
                co.T[b][d].x[2*p+q][2*j+l]+=A[b][y][p][j]*A[d][y][q][l];
        }
    }
    void apply(int D,const double* a,double* signal) {
        std::vector<double> work(2*D,0.);
        std::copy(a,a+D,work.begin());
        for(int bit=1;bit<D;bit*=2){
            for(int i=0;i<D;i+=2*bit)for(int k=i;k<i+bit;k++){
                double y00=work[k],y01=work[k+bit],y10=work[D+k],y11=work[D+k+bit];
                for(int b=0;b<2;b++)for(int j=0;j<2;j++)
                    work[D*j+k+bit*b]=A[b][0][0][j]*y00+A[b][1][0][j]*y01+
                                      A[b][0][1][j]*y10+A[b][1][1][j]*y11;
            }
        }
        for(int i=0;i<D;i++)signal[i]=work[i]+work[i+D];
    }
    double diag(int D,const double* a) {
        std::vector<double> u(D);u[0]=1.;
        for(int step=1;step<D;step*=2){
            for(int j=0;j<step;j++){
                int p=j>=step/2 && step>1;
                u[j+step]=u[j]*A[0][1][p][1];u[j]*=A[0][0][p][0];
            }
        }
        double z=0.;for(int i=0;i<D;i++)z+=u[i]*a[i];return z;
    }
};
extern "C" void rc(int m,int N,int mode,const double* C,const double* S,const double* angles,
                const double* a,const double* w,double* Q,double* Qd,double* g,double* h,double* z) {
    int D=1<<m;
    std::vector<double> e(D);e[0]=1.;
    for(int i=0;i<N;i++){
        Mixer M(angles[0],angles[1],angles[2],angles[3]);
        if(mode&1){M.co.run(m,C,S,w,Q);M.apply(D,a,g);}
        if(mode&2)M.de.run(m,C,S,w,Qd);
        if(mode&10)*h=M.diag(D,a);
        if(mode&4)M.apply(D,e.data(),z);
        angles+=4;a+=D;w+=D;Q+=D;Qd+=D;g+=D;z+=D;h++;
    }
}
