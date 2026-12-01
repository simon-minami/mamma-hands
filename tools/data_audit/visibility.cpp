#include <cmath>
#include <algorithm>
// Two-sided ray-triangle intersections, with the same Euclidean 1 mm margin
// as the NumPy reference. Camera points and triangle vertices are doubles.
extern "C" void visible(const double* points, int np, const double* tri, int nt, double tol, unsigned char* out) {
 for(int i=0;i<np;i++) out[i]=1;
 for(int j=0;j<nt;j++) {
  const double* a=tri+9*j;const double* b=a+3;const double* c=a+6;
  double e1[3],e2[3],q[3];
  for(int k=0;k<3;k++){e1[k]=b[k]-a[k];e2[k]=c[k]-a[k];}
  q[0]=-a[1]*e1[2]+a[2]*e1[1];q[1]=-a[2]*e1[0]+a[0]*e1[2];q[2]=-a[0]*e1[1]+a[1]*e1[0];
  double numerator=e2[0]*q[0]+e2[1]*q[1]+e2[2]*q[2];
  bool front=a[2]>0&&b[2]>0&&c[2]>0;
  double xmin=0,xmax=0,ymin=0,ymax=0;
  if(front){xmin=std::min({a[0]/a[2],b[0]/b[2],c[0]/c[2]});xmax=std::max({a[0]/a[2],b[0]/b[2],c[0]/c[2]});ymin=std::min({a[1]/a[2],b[1]/b[2],c[1]/c[2]});ymax=std::max({a[1]/a[2],b[1]/b[2],c[1]/c[2]});}
  for(int i=0;i<np;i++) {
   if(!out[i])continue;const double* d=points+3*i;
   if(front&&d[2]>0){double x=d[0]/d[2],y=d[1]/d[2];if(x<xmin-1e-7||x>xmax+1e-7||y<ymin-1e-7||y>ymax+1e-7)continue;}
   double p[3]={d[1]*e2[2]-d[2]*e2[1],d[2]*e2[0]-d[0]*e2[2],d[0]*e2[1]-d[1]*e2[0]};
   double det=e1[0]*p[0]+e1[1]*p[1]+e1[2]*p[2];if(std::abs(det)<=1e-12)continue;
   double u=-(a[0]*p[0]+a[1]*p[1]+a[2]*p[2])/det;
   double v=(d[0]*q[0]+d[1]*q[1]+d[2]*q[2])/det;
   double t=numerator/det;
   double margin=tol/std::max(std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]),1e-9);
   if(u>=-1e-7&&v>=-1e-7&&u+v<=1+1e-7&&t>0&&t<1-margin)out[i]=0;
  }
 }
}
