// brain3d: seven 3D chapters of "A brain from three slices". The brains are real data (IXI), the rest is schematic.
// usage: brain3d <chapter> <W> <H> <fps> <marks.txt> <step> b0 ... bN ; frames as raw RGB + label block on stdout
#include "base_head.h"
#include "volume.h"
static map<string,double> MK;
const V BLU={.30,.60,.95},ICE={.55,.75,.95},GRN={.30,.80,.45},ORA={.98,.58,.18},PUR={.62,.45,.90},RED={.98,.28,.20},YEL={1.,.86,.35},WHI={.86,.88,.92},GREY={.50,.53,.58},DARK={.16,.19,.26},TEA={.18,.74,.68};
static void box(V c,V s,V col,double em=0,double al=1){ if(s.x<1e-3||s.y<1e-3||s.z<1e-3||al<.02)return; P.push_back({0,c,s*.5,col,em,al}); }
static void cyl(V c,double r,double h,V col,double em=0,double al=1){ if(r<1e-3||h<1e-3||al<.02)return; P.push_back({1,c,{r,h*.5,r},col,em,al}); }
static void sph(V c,double r,V col,double em=0,double al=1){ if(r<4e-3||al<.02)return; P.push_back({2,c,{r,r,r},col,em,al}); }
static void rod(V a,V b,double r,V col,double em=0){ V d=b-a; if(r<3e-3||dot(d,d)<1e-4)return; P.push_back({3,a,{r,r,r},col,em,1,b}); }
static void lab(const string&s,V p,double dx,double dy,double a){ if(a>.02) L.push_back({s,p,dx,dy,clamp01(a)}); }
static void tag(const string&s,V p,double a){ lab(s,p,0,0,a); }                 // sits on the thing itself, no line
static double M(const string&n){ auto i=MK.find(n); if(i==MK.end()){ static set<string> seen; if(seen.insert(n).second) fprintf(stderr,"NO MARK %s\n",n.c_str()); return 1e9; } return i->second; }
static double at(const string&n,double d=.7,double dl=0){ return ease((T-M(n)-dl)/d); }
static double on(int i,double dl=0,double d=.6){ return i==0&&dl==0?1:ease((T-B[i]-dl)/d); }
static double off(int i,double d=.5){ return i+1>=(int)B.size()?1:1-ease((T-B[i]+d*.6)/d); }
static double in(int i,double dl=0){ return on(i,dl)*off(i+1); }
static void cap(const string&s,int i,double a=1){ double v=a*off(i+1); if(v>.02) L.push_back({"^"+s,CAM.tgt,0,0,clamp01(v)}); }
static void camk(const vector<Cam>&K){ int n=K.size(); auto D=[](double d){ return d<0?-d:d*.86; }; CAM=K[0]; CAM.dist=D(CAM.dist); for(int i=1;i<n&&i+1<(int)B.size();i++){ double f=ease((T-B[i]+.6)/1.9); CAM.tgt=mix(CAM.tgt,K[i].tgt,f); CAM.az=mix(CAM.az,K[i].az,f); CAM.el=mix(CAM.el,K[i].el,f); CAM.dist=mix(CAM.dist,D(K[i].dist),f); } CAM.az+=3.2*sin(T*.22); CAM.el+=.8*sin(T*.31); }
static double pulse(double sp=1,double ph=0){ return .5+.5*sin(T*4*sp+ph); }
// ---------- things
static void model(V c,double s,V col,double a=1,double glow=0,double busy=.3){ if(a<.02||s<.02) return; double e=s*.5; const double r=.02*s+.015;
  for(int i=0;i<4;i++){ double y=(i&1)?e:-e,z=(i&2)?e:-e; rod(c+V{-e,y,z},c+V{e,y,z},r*a,col,.35+glow); rod(c+V{y,-e,z},c+V{y,e,z},r*a,col,.35+glow); rod(c+V{y,z,-e},c+V{y,z,e},r*a,col,.35+glow); }
  for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<3;k++){ V p=c+V{(i-1.5)*s*.24,(j-1.5)*s*.24,(k-1)*s*.28}; double w=max(0.,sin(T*3.-i*1.3+j*.7+k*.9)); sph(p,s*.062*a,mix(col,WHI,.25),.12+glow*.7+busy*w*w); }
  box(c,V{s,s,s}*.98,col,.05+glow*.25,.13*a); }
static void page(V c,double s,V col,double a=1,double em=.05,int lines=5){ if(a<.02) return; double w=1.0*s*a,h=1.35*s*a; box(c,{w,h,.07*s},WHI,em); box(c+V{0,h*.40,.045*s},{w*.86,h*.10,.03*s},col,.25+em); for(int i=0;i<lines;i++) box(c+V{-w*(i%3==2?.13:.04),h*(.24-.13*i),.045*s},{w*(i%3==2?.52:.72),h*.045,.03*s},GREY,.05+em*.5); }
static void person(V c,double s,V col,double a=1){ if(a<.02) return; s*=a; rod(c+V{0,.35*s,0},c+V{0,.95*s,0},.34*s,col,.1); sph(c+V{0,1.68*s,0},.30*s,mix(col,WHI,.45),.1); }
static void tray(V c,double w,int n,int fill,V col,double a=1,double em=.1,double hot=0){ if(a<.02) return; box(c,{w*a,.14,1.5},DARK,.05); box(c+V{0,.1,.78},{w*a,.3,.08},col,em+.15); box(c+V{0,.1,-.78},{w*a,.3,.08},col,em+.15); double st=w/n; for(int i=0;i<fill&&i<n;i++) box(c+V{(-w/2+st*(i+.5))*a,.2,0},{st*.78*a,.24,1.15},mix(col,YEL,hot),em); }
static void frame(V c,V s,V col,double g,double em=.2){ if(g<.02) return; double x=s.x/2,y=s.y,z=s.z/2,r=.09; double q=clamp01(g*2),h=clamp01(g*2-1);
  for(int k=-1;k<=1;k+=2){ rod(c+V{-x,.1,k*z},c+V{-x+2*x*q,.1,k*z},r,col,em); rod(c+V{k*x,.1,-z},c+V{k*x,.1,-z+2*z*q},r,col,em); for(int m=-1;m<=1;m+=2) rod(c+V{k*x,.1,m*z},c+V{k*x,.1+(y-.1)*h,m*z},r*(h>.01),col,em); if(h>.98){ rod(c+V{-x,y,k*z},c+V{x,y,k*z},r,col,em); rod(c+V{k*x,y,-z},c+V{k*x,y,z},r,col,em); } } }
static void arrow(V a,V b,double r,V col,double g=1,double em=.4){ if(g<.03) return; V e=mix(a,b,g),d=norm(b-a); V side=norm(cross(d,fabs(d.y)>.9?V{1,0,0}:V{0,1,0})); V up=fabs(d.z)>.9?side:cross(side,d); if(fabs(d.z)<.9) side=up; rod(a,e,r,col,em); rod(e,e-d*(r*6)+side*(r*4),r,col,em); rod(e,e-d*(r*6)-side*(r*4),r,col,em); }
static V arc(V a,V b,double h,double t){ V p=mix(a,b,t); p.y+=h*4*t*(1-t); return p; }
static void panel(V c,int nx,int ny,double st,V col,double a=1,double em=.1,int wave=0,double al=1){ if(a<.02) return; for(int i=0;i<nx;i++)for(int j=0;j<ny;j++){ double w=wave?.5*max(0.,sin(T*4-(i+j)*.5)):0; box(c+V{(i-(nx-1)/2.)*st,(j-(ny-1)/2.)*st,0},V{st*.8,st*.8,st*.8}*a,mix(col,WHI,.14*((i*7+j*13)%5)/4.),em+w,al); } }
static double rnd(int i){ double x=sin(i*127.1+11.7)*43758.5453; return x-floor(x); }

