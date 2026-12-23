// from memory_gap_3d chip3d.cpp (own ray tracer, 20.12.2026)
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
struct V{double x,y,z;};
static inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V operator*(V a,double s){return {a.x*s,a.y*s,a.z*s};}
static inline V mul(V a,V b){return {a.x*b.x,a.y*b.y,a.z*b.z};}
static inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static inline V norm(V a){double l=sqrt(dot(a,a));return a*(1/l);}
static inline V mix(V a,V b,double t){return a*(1-t)+b*t;}
static inline double mix(double a,double b,double t){return a*(1-t)+b*t;}
static inline double clamp01(double x){return x<0?0:(x>1?1:x);}
static inline double ease(double x){x=clamp01(x);return x*x*(3-2*x);}
struct Prim{int ty;V c,h;V col;double em,al;V e{0,0,0};};   // ty 0 box (h = half size), 1 cylinder along y (h.x radius, h.y half height)
struct Lab{string s;V p;double dx,dy,a;};
struct Cam{V tgt;double az,el,dist;};
static vector<Prim> P; static vector<Lab> L; static double T=0,FADE=1; static vector<double> B; static Cam CAM;
