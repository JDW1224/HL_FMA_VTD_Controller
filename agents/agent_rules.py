"""Actual OBB boundary crossings and observed junction turns; no planned path/events."""
import math,os,sys,time,collections
sys.path.insert(0,os.path.expanduser("~/hlvtd_controller"))
from agent_base import Agent,main,MAP_XODR
from scoring_geometry import box,intersect,angle,project
class RulesAgent(Agent):
 name="rules"
 period=0.1
 def __init__(self):
  super().__init__()
  os.chdir(os.path.expanduser("~/hlvtd_controller"))
  from odr_map import OdrMap
  self.m=OdrMap(MAP_XODR);self.grid={};self.pending={};self.cooldown={};self.previous=None
  self.sig_hist=collections.deque();self.turn=None;self.off_since=None;self.cw_since=None;self.cw_id=None;self.serial=0
  self.n_solid=0
  for rid,road in self.m.roads.items():
   if str(road.junction) not in ("-1","None"):continue
   for j,poly in enumerate(self.m.sample_lane_boundaries(rid)):
    if poly.get("color")!="white":continue
    for a,b in zip(poly["pts"],poly["pts"][1:]):
     length=math.hypot(b[0]-a[0],b[1]-a[1])
     if length<0.1 or length>4:continue
     item=(rid,j,a,b,poly["type"])
     for gx in range(int(min(a[0],b[0])//10)-1,int(max(a[0],b[0])//10)+2):
      for gy in range(int(min(a[1],b[1])//10)-1,int(max(a[1],b[1])//10)+2):
       self.grid.setdefault((gx,gy),[]).append(item)
  self.say("OBB physical boundary observer ready; no controller maneuver labels")
 def on_gap(self):
  super().on_gap();self.previous=None;self.pending.clear();self.turn=None;self.sig_hist.clear();self.off_since=None
 def emit(self,key,rule,msg,e,**ev):
  self.finding(key,rule,msg,xy=(e["x"],e["y"]),evidence=ev)
 def signal_ok(self,start,direction,now):
  return any(start-3<=t<=min(now,start+3) and sig==direction for t,sig in self.sig_hist)
 def on_state(self,d):
  e=d["ego"];x,y,h=e["x"],e["y"],e["heading"];v=e["speedEst"];now=time.monotonic();sig=d.get("control",{}).get("turnSignal",0)
  self.sig_hist.append((now,sig))
  while self.sig_hist and now-self.sig_hist[0][0]>12:self.sig_hist.popleft()
  if self.previous and math.hypot(x-self.previous[0],y-self.previous[1])>15:
   self.on_gap()
  shape=box(x,y,h)
  # Rear axle crosswalk measurement exactly as specified.
  cw=next((c for c in self.m.crosswalks if abs((x-c["x"])*math.cos(c["hdg"])+(y-c["y"])*math.sin(c["hdg"]))<=c["length"]/2 and abs(-(x-c["x"])*math.sin(c["hdg"])+(y-c["y"])*math.cos(c["hdg"]))<=c["width"]/2),None)
  key=id(cw) if cw else None
  if cw and v*3.6<=1:
   if self.cw_id!=key or self.cw_since is None:self.cw_since=now;self.cw_id=key;self.serial+=1
   if now-self.cw_since>=3:self.emit("cw_%s"%self.serial,"rule 12 minor","후륜축 횡단보도 내 1km/h 이하 3초 이상",e,durationS=now-self.cw_since,speedKmh=v*3.6)
  else:self.cw_since=None;self.cw_id=None
  # Observe an OBB entering and fully crossing a physical white boundary.
  if self.previous:
   for rid,j,a,b,mark in self.grid.get((int(x//10),int(y//10)),[]):
    uid=(rid,j)
    if uid in self.pending or now<self.cooldown.get(uid,0):continue
    if not any(intersect(c,q,a,b) for c,q in zip(shape,shape[1:]+shape[:1])):continue
    dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy);nx,ny=-dy/length,dx/length
    old=(self.previous[0]-a[0])*nx+(self.previous[1]-a[1])*ny
    if abs(old)<0.1:continue
    side=1 if old>0 else -1
    travel_normal=(-side*nx,-side*ny)
    left=travel_normal[0]*(-math.sin(h))+travel_normal[1]*math.cos(h)
    direction=1 if left>0 else 2
    self.serial+=1
    self.pending[uid]=dict(start=now,a=a,n=(nx,ny),side=side,mark=mark,dir=direction,serial=self.serial,completed=False,ok=self.signal_ok(now,direction,now))
  for uid,r in list(self.pending.items()):
   vals=[(px-r["a"][0])*r["n"][0]+(py-r["a"][1])*r["n"][1] for px,py in shape]
   signed=[q*r["side"] for q in vals];elapsed=now-r["start"]
   r["ok"] |= self.signal_ok(r["start"],r["dir"],now)
   if max(signed)<-0.05 and not r["completed"]:
    r["completed"]=True;r["finish"]=now
    if r["mark"]=="solid":
     self.n_solid+=1;sev="major" if self.n_solid>=2 else "minor"
     self.emit("solid_%s"%r["serial"],"rule 6 "+sev,"OBB가 실선 경계를 완전히 넘어 차로 변경",e,boundary=uid,count=self.n_solid)
    elif "solid" in r["mark"]:self.emit("mixed_%s"%r["serial"],"boundary review","복합 실선 경계: 통과 방향별 허용 여부 미확정",e,boundary=uid)
   if r["completed"] and not r["ok"]:
    self.emit("lane_review_%s"%r["serial"],"lane departure review","OBB가 차선을 완전히 넘음: 유의미한 이탈 여부 검토 (운영측 수치 미제공)",e,boundary=uid)
   if r["completed"] and elapsed>=3:
    if not r["ok"]:self.emit("sig_%s"%r["serial"],"rule 13 minor","실제 OBB 차로 변경, 시작 후 3초 내 해당 방향 미점등",e,direction=r["dir"],boundary=uid,window="start-3 to start+3; provisional interpretation")
    if now-r["finish"]>=1 and sig==r["dir"]:self.emit("cancel_%s"%r["serial"],"indicator review","차로 변경 완료 후 점등 지속 (소등 허용시간 미제공, 감점 아님)",e,afterCompletionS=now-r["finish"])
    self.cooldown[uid]=now+1;del self.pending[uid]
   elif (not r["completed"] and elapsed>0.3 and min(signed)>0.05) or elapsed>15:
    self.cooldown[uid]=now+1;del self.pending[uid]
  # Junction geometry + actual heading change determine left/right turns.
  rid,_,_=self.m.nearest_road_s(x,y);road=self.m.roads.get(rid)
  junction=road is not None and str(road.junction) not in ("-1","None")
  if junction and self.turn is None:
   self.serial+=1;self.turn=dict(h=h,start=now,serial=self.serial,ok=False)
  if self.turn:
   r=self.turn;delta=angle(h-r["h"])
   if abs(delta)>math.radians(25):
    direction=1 if delta>0 else 2;r["direction"]=direction
    r["ok"] |= self.signal_ok(r["start"],direction,now)
    if now-r["start"]>=3 and not r["ok"]:self.emit("turn_%s"%r["serial"],"indicator review","실제 교차로 회전 시 해당 방향 미점등 (회전 감점 기준 미제공)",e,direction=direction,headingChangeDeg=math.degrees(delta))
   if not junction and now-r["start"]>0.5:
    self.off_since=(now,r.get("direction"),r["serial"]);self.turn=None
  if self.off_since:
   t,di,num=self.off_since
   if di and now-t>1 and sig==di:self.emit("turnoff_%s"%num,"indicator review","회전 종료 후 점등 지속 (소등 시간은 진단 기준 1초)",e)
   if sig==0 or now-t>5:self.off_since=None
  self.previous=(x,y,h,now)
if __name__=="__main__":main(RulesAgent)
