"""Signal stop timing and observed pedestrian crossing; no activeEvent gate."""
import math,os,sys,time
sys.path.insert(0,os.path.expanduser("~/hlvtd_controller"))
from agent_base import Agent,main,MAP_XODR
from scoring_geometry import project,angle
class EventAgent(Agent):
 name="events";period=0.1
 def __init__(self):
  super().__init__();os.chdir(os.path.expanduser("~/hlvtd_controller"))
  from odr_map import OdrMap
  self.m=OdrMap(MAP_XODR);self.tl=None;self.vrus={};self.serial=0;self.previous=None
 def on_gap(self):
  super().on_gap();self.tl=None;self.vrus={};self.previous=None
 @staticmethod
 def crossing_surface(road,o):
  """Current VRU footprint against driving lanes only; None means unknown."""
  if road is None:return None
  station,lt,rh=project(road,o["x"],o["y"])
  rx,ry,_=road.xy_hdg(station)
  longitudinal=(o["x"]-rx)*math.cos(rh)+(o["y"]-ry)*math.sin(rh)
  # Projection at a road end must not create an infinite crossing corridor.
  if abs(longitudinal)>max(2.,o["length"]):return None
  sec=road.lane_section_at(station)
  if sec is None:return None
  rel=o["heading"]-rh
  extent=(abs(math.sin(rel))*o["length"]+abs(math.cos(rel))*o["width"])/2
  bands=[]
  for sign in (1,-1):
   edge=road.lane_offset_at(station)
   for lid in sorted((k for k in sec.lanes if k*sign>0),key=abs):
    lane=sec.lanes[lid];outer=edge+sign*max(0.,lane.width_at(station-sec.s))
    if lane.type=="driving" and abs(outer-edge)>0.01:bands.append((min(edge,outer),max(edge,outer)))
    edge=outer
  if not bands:return None
  return any(lt+extent>lo and lt-extent<hi for lo,hi in bands),lt,rh
 def emit(self,key,rule,msg,e,**ev):self.finding(key,rule,msg,xy=(e["x"],e["y"]),evidence=ev)
 def on_state(self,d):
  e=d["ego"];g=d["debug"];now=time.monotonic();v=e["speedEst"]
  if self.previous and math.hypot(e["x"]-self.previous[0],e["y"]-self.previous[1])>15:self.on_gap()
  self.previous=(e["x"],e["y"])
  tl=d.get("trafficLight") or {};tid=tl.get("id");state=tl.get("stateName")
  dist=g.get("tlDistM");reason=g.get("tlReason")
  valid=tid and dist is not None and reason not in ("OFF_BEARING","NO_MAP_POSITION","NO_SIGNAL","WRONG_LANE")
  if valid and (self.tl is None or self.tl["id"]!=tid) and 0<=dist<=60:
   self.serial+=1;self.tl=dict(id=tid,serial=self.serial,last=dist,state=state,since=None,stop=None,pause=False,closed=False)
  r=self.tl
  if r and valid and tid==r["id"] and not r["closed"]:
   red=state=="RED";flash=state in ("FLASHING","FLASHING_RED")
   if (red or flash) and v<=0.1:
    if r["since"] is None:r["since"]=now
    duration=now-r["since"]
    if duration>=0.5:
     r["stop"]=(dist,duration)
     if 0<=dist<2:r["pause"]=True
   else:r["since"]=None
   # The supplied distance is already FRONT BUMPER distance: no subtraction.
   crossed=r["last"]>=0 and dist<0
   if crossed and not r["closed"]:
    r["closed"]=True
    if red:self.emit("red_%s"%r["serial"],"rule 7 major","적색 상태에서 앞범퍼 정지선 통과",e,bumperDistanceM=dist,signal=state)
    if flash and not r["pause"]:self.emit("flash_%s"%r["serial"],"rule 9 major","적색점멸: 2m 미만에서 0.5초 정지 없이 통과",e,bumperDistanceM=dist)
   if r["state"] in ("RED","FLASHING","FLASHING_RED") and state in ("GREEN","LEFT_ARROW","GREEN_LEFT"):
    if r["stop"] and r["state"]=="RED":
     stop,duration=r["stop"]
     if stop>=2:self.emit("red_far_%s"%r["serial"],"rule 7 minor","적색 대기 최종 정지 위치가 앞범퍼 기준 2m 이상",e,bumperDistanceM=stop,durationS=duration)
     elif stop<0:self.emit("red_past_%s"%r["serial"],"rule 7 major","정지선 초과 후 적색 정지",e,bumperDistanceM=stop)
   r["last"],r["state"]=dist,state
  # Geometric crossing observer: track actual moving VRUs until they leave
  # the carriageway. No controller PEDESTRIAN_YIELD/OVERTAKE label is read.
  rid,_,_=self.m.nearest_road_s(e["x"],e["y"]);road=self.m.roads.get(rid)
  if road is None:return
  seen=set()
  for o in d.get("objects",[]):
   if o.get("kind")!="pedestrian_or_cyclist" or o.get("height",0)>2.5:continue
   oid=o["id"];seen.add(oid)
   fwd=(o["x"]-e["x"])*math.cos(e["heading"])+(o["y"]-e["y"])*math.sin(e["heading"])
   q=self.vrus.get(oid)
   # Reproject at the object's current station, never a frozen ego tangent.
   observed_road=self.m.roads.get(q["road"]) if q else road
   surface=self.crossing_surface(observed_road,o)
   if surface is None:
    if q:
     self.emit("ped_geometry_%s"%q["serial"],"pedestrian review","횡단 영역 연결 불확실: 감점 보류",e,objectId=oid)
     del self.vrus[oid]
    continue
   on_driving,lt,rh=surface
   if not on_driving:
    if q:del self.vrus[oid]
    continue
   moving=abs(o.get("speed",0)*math.sin(o["heading"]-rh))>0.15
   if q is None and moving and 0<fwd<35:
    self.serial+=1
    q=dict(road=rid,stopped=False,serial=self.serial,far=fwd)
    self.vrus[oid]=q
   if q is None:continue
   if v<=0.1:q["stopped"]=True
   elif q["stopped"] and v>1/3.6:
    self.emit("ped_resume_%s"%q["serial"],"rule 10 major","횡단자가 차도에서 벗어나기 전 정지 후 재출발",e,objectId=oid,speedKmh=v*3.6,lateralM=lt,roadId=q["road"])
   if q["far"]>=0 and fwd<0 and not q["stopped"]:
    self.emit("ped_pass_%s"%q["serial"],"rule 10 major","관측된 횡단자에 대해 정지 없이 통과",e,objectId=oid,roadId=q["road"])
   q["far"]=fwd
  for oid in list(self.vrus):
   if oid not in seen:
    self.emit("ped_lost_%s"%self.vrus[oid]["serial"],"pedestrian review","횡단 대상 소실: 완료 여부 미판정",e,objectId=oid);del self.vrus[oid]
if __name__=="__main__":main(EventAgent)
