#include <stdio.h>
#include <math.h>
#include "../comuni/generazione_serie.h"
#include "../comuni/identificazione.h"

int main(){
  double x[4]={1,2,3,4}, g[2];
  int N=autocovarianze(x,4,0,1,g); printf("N=%d g0=%.17g g1=%.17g\n",N,g[0],g[1]);
  printf("d=1 -> %d\n", autocovarianze(x,4,1,1,g));
  double gm[11], s2[11], pa[11], ph[11];
  for(int k=0;k<=10;k++) gm[k]=pow(0.6,k)/(1-0.36);
  durbin_levinson(gm,10,s2,pa,ph); double e=0; for(int k=2;k<=10;k++) e=fmax(e,fabs(pa[k]));
  printf("AR1: pacf1=%.15f max|pacf_k>=2|=%.2e s2_1=%.15f s2_10=%.15f\n",pa[1],e,s2[1],s2[10]);
  double pc[3]={0,0.5,0.4}, phi[3]; pacf_to_phi(2,pc,phi); printf("pacf_to_phi: %.15f %.15f\n",phi[1],phi[2]);
  double r[11]; r[0]=1; r[1]=phi[1]/(1-phi[2]); for(int k=2;k<=10;k++) r[k]=phi[1]*r[k-1]+phi[2]*r[k-2];
  durbin_levinson(r,10,s2,pa,ph); e=0; for(int k=3;k<=10;k++) e=fmax(e,fabs(pa[k]));
  printf("AR2: pacf %.15f %.15f max|resto|=%.2e\n",pa[1],pa[2],e);
  durbin_levinson(r,2,s2,pa,ph); printf("AR2: phi %.15f %.15f\n",ph[1],ph[2]);
}
