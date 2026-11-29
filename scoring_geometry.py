"""Observed vehicle geometry; independent of controller planning labels."""
import math
FRONT, REAR, HALF = 3.808, 1.04, 1.886/2

def box(x,y,h,front=FRONT,rear=REAR,half=HALF):
 c,s=math.cos(h),math.sin(h)
 return [(x+a*c-b*s,y+a*s+b*c) for a,b in ((front,half),(front,-half),(-rear,-half),(-rear,half))]

def overlap(a,b):
 """SAT: includes edge/edge contact and full containment, not only corners."""
 depth=float('inf')
 for poly in (a,b):
  for p,q in zip(poly,poly[1:]+poly[:1]):
   dx,dy=q[0]-p[0],q[1]-p[1];n=math.hypot(dx,dy)
   if n<1e-9:continue
   axis=(-dy/n,dx/n)
   aa=[x*axis[0]+y*axis[1] for x,y in a];bb=[x*axis[0]+y*axis[1] for x,y in b]
   d=min(max(aa),max(bb))-max(min(aa),min(bb))
   if d < -1e-8:return None
   depth=min(depth,max(0.,d))
 return depth

def intersect(a,b,c,d):
 def cross(u,v):return u[0]*v[1]-u[1]*v[0]
 u=(b[0]-a[0],b[1]-a[1]);v=(d[0]-c[0],d[1]-c[1]);w=(c[0]-a[0],c[1]-a[1])
 den=cross(u,v)
 if abs(den)<1e-9:return False
 t=cross(w,v)/den;q=cross(w,u)/den
 return 0<=t<=1 and 0<=q<=1

def angle(a):return math.atan2(math.sin(a),math.cos(a))

def project(road,x,y):
 step=max(1.,road.length/100)
 ss=[min(road.length,i*step) for i in range(math.ceil(road.length/step)+1)]
 s=min(ss,key=lambda s:(road.xy_hdg(s)[0]-x)**2+(road.xy_hdg(s)[1]-y)**2)
 lo,hi=max(0,s-step),min(road.length,s+step)
 for _ in range(16):
  a,b=(2*lo+hi)/3,(lo+2*hi)/3
  ax,ay,_=road.xy_hdg(a);bx,by,_=road.xy_hdg(b)
  if (ax-x)**2+(ay-y)**2<(bx-x)**2+(by-y)**2:hi=b
  else:lo=a
 s=(lo+hi)/2;rx,ry,h=road.xy_hdg(s)
 return s,-(x-rx)*math.sin(h)+(y-ry)*math.cos(h),h
