// ---------- tracing
struct Node{V lo,hi;int l,r,s,n;}; static vector<Node> NODES; static vector<int> IDX;
static void bounds(const Prim&p,V&lo,V&hi){ if(p.ty==3){ double r=p.h.x; lo={min(p.c.x,p.e.x)-r,min(p.c.y,p.e.y)-r,min(p.c.z,p.e.z)-r}; hi={max(p.c.x,p.e.x)+r,max(p.c.y,p.e.y)+r,max(p.c.z,p.e.z)+r}; return; } lo=p.c-p.h; hi=p.c+p.h; }
static int build(int s,int n){ Node nd; nd.lo={1e30,1e30,1e30}; nd.hi={-1e30,-1e30,-1e30};
  for(int i=s;i<s+n;i++){ V lo,hi; bounds(P[IDX[i]],lo,hi); nd.lo={min(nd.lo.x,lo.x),min(nd.lo.y,lo.y),min(nd.lo.z,lo.z)}; nd.hi={max(nd.hi.x,hi.x),max(nd.hi.y,hi.y),max(nd.hi.z,hi.z)}; }
  nd.s=s; nd.n=n; nd.l=nd.r=-1; int id=NODES.size(); NODES.push_back(nd); if(n<=4) return id;
  V d=nd.hi-nd.lo; int ax=(d.x>d.y&&d.x>d.z)?0:(d.y>d.z?1:2); auto key=[&](int a){const V&c=P[a].c; return ax==0?c.x:(ax==1?c.y:c.z);};
  nth_element(IDX.begin()+s,IDX.begin()+s+n/2,IDX.begin()+s+n,[&](int a,int b){return key(a)<key(b);});
  int l=build(s,n/2), r=build(s+n/2,n-n/2); NODES[id].l=l; NODES[id].r=r; NODES[id].n=0; return id; }
static inline bool hitbb(const V&lo,const V&hi,const V&o,const V&inv,double tmax){ double t0=0,t1=tmax; 
  double a=(lo.x-o.x)*inv.x,b=(hi.x-o.x)*inv.x; if(a>b)swap(a,b); t0=max(t0,a); t1=min(t1,b);
  a=(lo.y-o.y)*inv.y;b=(hi.y-o.y)*inv.y; if(a>b)swap(a,b); t0=max(t0,a); t1=min(t1,b);
  a=(lo.z-o.z)*inv.z;b=(hi.z-o.z)*inv.z; if(a>b)swap(a,b); t0=max(t0,a); t1=min(t1,b); return t0<=t1; }
static bool hitprim(const Prim&p,const V&o,const V&d,double&t,V&n){
  if(p.ty==0){ double t0=-1e30,t1=1e30; int ax=0; double sg=1; const double oo[3]={o.x-p.c.x,o.y-p.c.y,o.z-p.c.z},dd[3]={d.x,d.y,d.z},hh[3]={p.h.x,p.h.y,p.h.z};
    for(int a=0;a<3;a++){ if(fabs(dd[a])<1e-12){ if(fabs(oo[a])>hh[a]) return false; continue; } double ta=(-hh[a]-oo[a])/dd[a],tb=(hh[a]-oo[a])/dd[a]; double s=-1; if(ta>tb){swap(ta,tb);s=1;} if(ta>t0){t0=ta;ax=a;sg=s;} t1=min(t1,tb); if(t0>t1) return false; }
    if(t0<1e-6) return false; t=t0; n={0,0,0}; (ax==0?n.x:(ax==1?n.y:n.z))=sg; return true; }
  if(p.ty==2){ V q=o-p.c; double b=dot(q,d),c=dot(q,q)-p.h.x*p.h.x,D=b*b-c; if(D<0) return false; double tt=-b-sqrt(D); if(tt<1e-6) return false; t=tt; n=norm(q+d*tt); return true; }
  if(p.ty==3){ V ba=p.e-p.c,oa=o-p.c; double r=p.h.x,baba=dot(ba,ba),bard=dot(ba,d),baoa=dot(ba,oa),rdoa=dot(d,oa),oaoa=dot(oa,oa); double a=baba-bard*bard,b=baba*rdoa-baoa*bard,c=baba*oaoa-baoa*baoa-r*r*baba,h=b*b-a*c; if(h<0) return false;
    double tt=(-b-sqrt(h))/max(a,1e-12),y=baoa+tt*bard; if(y>0&&y<baba){ if(tt<1e-6) return false; t=tt; n=norm(oa+d*tt-ba*(y/baba)); return true; }
    V oc=(y<=0)?oa:o-p.e; b=dot(d,oc); c=dot(oc,oc)-r*r; h=b*b-c; if(h<=0) return false; tt=-b-sqrt(h); if(tt<1e-6) return false; t=tt; n=norm(oc+d*tt); return true; }
  double ox=o.x-p.c.x,oz=o.z-p.c.z,oy=o.y-p.c.y,r=p.h.x,hy=p.h.y; double best=1e30; V bn{0,1,0};
  double A=d.x*d.x+d.z*d.z,Bq=ox*d.x+oz*d.z,C=ox*ox+oz*oz-r*r; if(A>1e-12){ double D=Bq*Bq-A*C; if(D>=0){ double tt=(-Bq-sqrt(D))/A; double y=oy+tt*d.y; if(tt>1e-6&&fabs(y)<=hy){ best=tt; bn=norm(V{ox+tt*d.x,0,oz+tt*d.z}); } } }
  if(fabs(d.y)>1e-12){ double s=d.y<0?1:-1; double tt=(s*hy-oy)/d.y; if(tt>1e-6&&tt<best){ double x=ox+tt*d.x,z=oz+tt*d.z; if(x*x+z*z<=r*r){ best=tt; bn={0,s,0}; } } }
  if(best>1e29) return false; t=best; n=bn; return true; }
static int nearest(const V&o,const V&d,double&tb,V&nb,int skip){ int best=-1; tb=1e30; if(NODES.empty()) return -1; V inv{1/(fabs(d.x)<1e-12?1e-12:d.x),1/(fabs(d.y)<1e-12?1e-12:d.y),1/(fabs(d.z)<1e-12?1e-12:d.z)};
  int st[64],sp=0; st[sp++]=0; while(sp){ const Node&nd=NODES[st[--sp]]; if(!hitbb(nd.lo,nd.hi,o,inv,tb)) continue; if(nd.l<0){ for(int i=nd.s;i<nd.s+nd.n;i++){ int id=IDX[i]; if(id==skip) continue; double t; V n; if(hitprim(P[id],o,d,t,n)&&t<tb){tb=t;nb=n;best=id;} } } else { st[sp++]=nd.l; st[sp++]=nd.r; } }
  return best; }
static const V LDIR=norm(V{.45,1.,.55}), BG0={.035,.045,.075}, BG1={.09,.11,.17};
static bool shadowed(const V&o){ double t; V n; int skip=-1; V p=o; for(int k=0;k<6;k++){ int id=nearest(p,LDIR,t,n,skip); if(id<0) return false; if(P[id].al>.6) return true; p=p+LDIR*t; skip=id; } return false; }
static V trace(V o,V d){ V col{0,0,0}; double tr=1; int skip=-1; V bg=mix(BG0,BG1,clamp01(.5+d.y*1.5));
  VHit vh[24]; int nv=volhits(o,d,vh),iv=0; double trav=0;
  for(int it=0;it<72;it++){ double t; V n; int id=nearest(o,d,t,n,skip); double tg=(d.y<-1e-9)?(-o.y/d.y):1e30;
    if(iv<nv&&vh[iv].t-trav<min(id<0?1e30:t,tg)){ col=col+vh[iv].col*(tr*vh[iv].al); tr*=1-vh[iv].al; iv++; if(tr<.02) return col; continue; }
    if(id<0&&tg>1e29){ col=col+bg*tr; return col; }
    if(tg<t||id<0){ V p=o+d*tg; double gx=fabs(p.x/2-round(p.x/2))*2,gz=fabs(p.z/2-round(p.z/2))*2; double line=(min(gx,gz)<.025)?1:0; V g=mix(V{.085,.10,.145},V{.17,.20,.27},line);
      double sh=(shadowed(p+V{0,1e-4,0})||volshadow(p))?.55:1; double fog=clamp01((tg-25)/45); col=col+mix(g*sh,bg,fog)*tr; return col; }
    const Prim&pr=P[id]; V p=o+d*t; double dif=max(0.,dot(n,LDIR)); double sh=(dif>0&&shadowed(p+n*1e-4))?.35:1; double amb=.42+.16*n.y; double edge=1;
    if(pr.ty==0){ V q=p-pr.c; double dx=pr.h.x-fabs(q.x),dy=pr.h.y-fabs(q.y),dz=pr.h.z-fabs(q.z); double e=(fabs(n.x)>.5)?min(dy,dz):((fabs(n.y)>.5)?min(dx,dz):min(dx,dy)); edge=.62+.38*ease(e/.05); }
    V c=pr.col*((amb+.75*dif*sh)*edge)+mix(pr.col,V{1,1,1},.35)*pr.em; col=col+c*(tr*pr.al); tr*=1-pr.al; if(tr<.02) return col; o=p; trav+=t; skip=id; }
  return col+bg*tr; }
int main(int argc,char**argv){ if(argc<9){ fprintf(stderr,"usage\n"); return 1; } string ch=argv[1]; loadvols(argv[0]); int W=atoi(argv[2]),H=atoi(argv[3]); double fps=atof(argv[4]); { ifstream mf(argv[5]); string n; double t; while(mf>>n>>t) MK[n]=t; } int step=atoi(argv[6]);
  for(int i=7;i<argc;i++) B.push_back(atof(argv[i])); double END=B.back(); int NF=(int)(END*fps+.5); vector<unsigned char> img(W*H*3);
  map<string,void(*)()> S={{"gaps",sc_gaps},{"attention",sc_attention},{"train",sc_train},{"exam",sc_exam},{"lora",sc_lora},{"sharp",sc_sharp},{"honest",sc_honest}}; if(!S.count(ch)) return 2;
  for(int f=0;f<NF;f+=step){ T=f/fps; P.clear(); L.clear(); VS.clear(); S[ch](); FADE=min(ease(T/.5),ease((END-T)/.5));
    NODES.clear(); IDX.resize(P.size()); iota(IDX.begin(),IDX.end(),0); if(!P.empty()) build(0,P.size());
    double az=CAM.az*M_PI/180,el=CAM.el*M_PI/180; V eye=CAM.tgt+V{cos(el)*sin(az),sin(el),cos(el)*cos(az)}*CAM.dist; V fw=norm(CAM.tgt-eye),rt=norm(cross(fw,V{0,1,0})),upv=cross(rt,fw); double th=tan(17.5*M_PI/180);
    #pragma omp parallel for schedule(dynamic,4)
    for(int y=0;y<H;y++) for(int x=0;x<W;x++){ V c{0,0,0}; for(int s=0;s<4;s++){ double sx=(x+.25+.5*(s&1))/W*2-1, sy=1-(y+.25+.5*(s>>1))/H*2; V d=norm(fw+rt*(sx*th*W/H)+upv*(sy*th)); c=c+trace(eye,d); }
      c=c*(.25*FADE); unsigned char*o=&img[(y*W+x)*3]; o[0]=(unsigned char)(255*pow(clamp01(c.x),.9)); o[1]=(unsigned char)(255*pow(clamp01(c.y),.9)); o[2]=(unsigned char)(255*pow(clamp01(c.z),.9)); }
    fwrite(img.data(),1,img.size(),stdout); string blk; char buf[600];
    for(auto&l:L){ V v=l.p-eye; double z=dot(v,fw); if(z<.1) continue; double sx=dot(v,rt)/(z*th*W/H), sy=dot(v,upv)/(z*th); snprintf(buf,600,"%d\t%s\t%.1f\t%.1f\t%.0f\t%.0f\t%.3f\n",f,l.s.c_str(),(sx+1)/2*W,(1-sy)/2*H,l.dx,l.dy,l.a*FADE); blk+=buf; }
    unsigned int n=blk.size(); fwrite(&n,4,1,stdout); fwrite(blk.data(),1,n,stdout); 
  }
  return 0; }
