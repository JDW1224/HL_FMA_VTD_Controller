import sys,math,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"agents"))
from scoring_geometry import box,overlap
import scoring_report
from agent_events import EventAgent
class Geometry(unittest.TestCase):
 def test_edge_intersection_without_corner_containment(self):
  self.assertIsNotNone(overlap(box(0,0,0,3,3,.3),box(0,0,math.pi/2,3,3,.3)))
 def test_containment(self):self.assertIsNotNone(overlap(box(0,0,0,3,3,3),box(0,0,0,.2,.2,.2)))
 def test_separated(self):self.assertIsNone(overlap(box(0,0,0),box(20,0,0)))
 def test_exact_touch(self):self.assertIsNotNone(overlap(box(0,0,0,1,1,1),box(2,0,0,1,1,1)))
class Aggregate(unittest.TestCase):
 def test_highest_severity_once_and_all_items(self):
  rows=[dict(rule="rule 8 minor",eventId="a"),dict(rule="rule 8 major",eventId="b"),dict(rule="rule 8 major",eventId="c"),dict(rule="rule 12 minor",eventId="d"),dict(rule="rule 13 minor",eventId="e")]
  with tempfile.TemporaryDirectory() as d:
   Path(d,"findings.jsonl").write_text('\n'.join(json.dumps(r) for r in rows))
   with patch.object(scoring_report,"OUT",d):r=scoring_report.result()
  self.assertEqual(r["total"],-12)
 def test_unknown_rule_not_penalty(self):
  with tempfile.TemporaryDirectory() as d:
   Path(d,"findings.jsonl").write_text(json.dumps(dict(rule="indicator review")))
   with patch.object(scoring_report,"OUT",d):self.assertEqual(scoring_report.result()["total"],0)
class Signals(unittest.TestCase):
 def make(self):
  a=EventAgent.__new__(EventAgent);a.tl=None;a.vrus={};a.serial=0;a.previous=None;a.m=type("Map",(),{"nearest_road_s":lambda self,x,y:(None,0,0),"roads":{}})();a.out=[]
  a.emit=lambda key,rule,msg,e,**kw:a.out.append((rule,kw))
  return a
 def tick(self,a,t,dist,state="RED",speed=0):
  d=dict(ego=dict(x=0,y=0,heading=0,speedEst=speed),debug=dict(tlDistM=dist,tlReason="HOLDING"),trafficLight=dict(id=7,stateName=state))
  with patch("agent_events.time.monotonic",return_value=t):a.on_state(d)
 def test_exact_two_is_minor(self):
  a=self.make();self.tick(a,10,2);self.tick(a,10.5,2);self.tick(a,11,2,"GREEN")
  self.assertIn("rule 7 minor",[r for r,_ in a.out])
 def test_under_two_is_valid_no_double_subtraction(self):
  a=self.make();self.tick(a,10,1.8);self.tick(a,10.5,1.8);self.tick(a,11,1.8,"GREEN")
  self.assertEqual(a.out,[])
 def test_flash_requires_half_second(self):
  a=self.make();self.tick(a,10,1,"FLASHING");self.tick(a,10.4,1,"FLASHING");self.tick(a,10.6,-.1,"FLASHING",1)
  self.assertIn("rule 9 major",[r for r,_ in a.out])
 def test_flash_valid_half_second(self):
  a=self.make();self.tick(a,10,1,"FLASHING");self.tick(a,10.5,1,"FLASHING");self.tick(a,11,-.1,"FLASHING",1)
  self.assertEqual(a.out,[])
 def test_red_cross_after_stop_still_major(self):
  a=self.make();self.tick(a,10,1);self.tick(a,10.5,1);self.tick(a,11,-.1,speed=1)
  self.assertIn("rule 7 major",[r for r,_ in a.out])
class Regressions(Signals):
 def test_green_cross_then_red_stop_is_not_violation(self):
  a=self.make();self.tick(a,10,1,"GREEN",2);self.tick(a,11,-1,"GREEN",2)
  self.tick(a,12,-5,"RED");self.tick(a,13,-5,"RED");self.tick(a,14,-5,"GREEN")
  self.assertEqual(a.out,[])
 def test_clearance_corners_use_perimeter_order(self):
  from agent_clearance import ClearanceAgent
  a=ClearanceAgent.__new__(ClearanceAgent)
  self.assertEqual(a.corners(3,4,.7),box(3,4,.7))
 def test_sidewalk_clears_but_partial_body_on_road_does_not(self):
  from types import SimpleNamespace as NS
  lane=lambda kind,width:NS(type=kind,width_at=lambda ds:width)
  road=NS(length=100,xy_hdg=lambda s:(s,0,0),lane_offset_at=lambda s:0,
          lane_section_at=lambda s:NS(s=0,lanes={-1:lane("driving",3),-2:lane("sidewalk",4)}))
  o=dict(x=30,y=-4,heading=1.57,length=.6,width=.7)
  self.assertFalse(EventAgent.crossing_surface(road,o)[0])
  o["y"]=-3.1
  self.assertTrue(EventAgent.crossing_surface(road,o)[0])
 def test_road_end_is_unknown_not_infinite_crossing(self):
  from types import SimpleNamespace as NS
  road=NS(length=100,xy_hdg=lambda s:(s,0,0))
  self.assertIsNone(EventAgent.crossing_surface(road,dict(x=120,y=0,length=.6)))
if __name__=="__main__":unittest.main()
