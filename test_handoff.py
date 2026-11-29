import unittest
from types import SimpleNamespace
from controller import update_overtake_wait, local_path_feasible
class HandoffTests(unittest.TestCase):
    def test_wait(self):
        g=SimpleNamespace(lead_stopped_since=None); lead={"id":2,"gap":11.,"speed":0.}
        self.assertFalse(update_overtake_wait(g,lead,0.5,0,[]))
        self.assertFalse(update_overtake_wait(g,lead,0.5,4.99,[]))
        self.assertTrue(update_overtake_wait(g,lead,0.5,5,[]))
        self.assertFalse(update_overtake_wait(g,lead,0.5,6,["pedestrian"]))
        self.assertFalse(update_overtake_wait(g,lead,0.5,7,[]))
        self.assertFalse(update_overtake_wait(g,dict(lead,id=3),0.5,12,[]))
        self.assertFalse(update_overtake_wait(g,lead,1.,20,[]))
        self.assertFalse(update_overtake_wait(g,dict(lead,gap=20),0.5,30,[]))
        self.assertFalse(update_overtake_wait(g,dict(lead,speed=1),0.5,40,[]))
    def test_geometry(self):
        self.assertFalse(local_path_feasible([(0,0),(2,0),(2,2),(4,2)]))
        self.assertTrue(local_path_feasible([(0,0),(2,0),(4,0),(6,0)]))

    def test_acc_and_pedestrian_choose_stronger_not_sum(self):
        from unittest.mock import patch
        from controller import GlobalPathController, step
        from hlvtd_client import Frame, EgoState, TrafficLightState
        for pedestrian,expected in [(-2.,-2.),(-.2,-.5)]:
            g=GlobalPathController([(i*2.,0.,0.) for i in range(100)])
            f=Frame(EgoState(0,0,0,0,0,0),[],TrafficLightState(0,0))
            with patch('controller.find_lead_vehicle',return_value={"id":2,"gap":10.,"speed":0.}), patch('controller.acc_accel',return_value=-.5), patch('controller.vru_override',return_value=(pedestrian,{19},15.)):
                _,a,_,d=step(g,f,.5)
            self.assertEqual(a,expected)
            self.assertFalse(g.overtaking)
            self.assertIsNone(g.lead_stopped_since)
            self.assertIn('pedestrian',g.overtake_gate['blockers'])

    def test_unchanged_global_points_not_reclamped(self):
        from controller import build_local_path
        path=[(i*2.,0.,0.) for i in range(30)]
        # Legacy lane bounds can refer to the old lane while global path
        # has already crossed to the new lane. Do not manufacture a kink.
        pts,_,_=build_local_path(path,0,[{"x":100,"y":20,"hdg":0,"length":4,"width":2,"kind":"vehicle"}],avoid=[],bounds=[(5.,2.)]*30)
        self.assertTrue(all(abs(y)<1e-9 for x,y,h in pts))

    def test_passed_prefix_does_not_make_u_turn(self):
        from controller import build_local_path, local_path_feasible
        path=[(i*2.,0.,0.) for i in range(30)]
        for objects in [[],[{"x":80.,"y":10.,"hdg":0.,"length":4.,"width":2.,"kind":"vehicle"}]]:
            pts,_,_=build_local_path(path,0,objects,ego_pose=(5.8,.22,0.),avoid=[])
            self.assertEqual(pts[0],(5.8,.22,0.))
            self.assertTrue(all(p[0]>5.8 for p in pts[1:]))
            self.assertTrue(local_path_feasible(pts))

    def test_turn_tracking_anchor_is_not_planned_curvature(self):
        from controller import GlobalPathController,step
        from hlvtd_client import Frame,EgoState,TrafficLightState
        import math
        pts=[(445.0485,-18.1634,0.),(446.94,-17.59,0.),(448.62,-17.69,0.),(450.21,-18.21,0.),(451.62,-19.13,0.)]
        for i in range(len(pts)-1):
            x,y,_=pts[i];b=pts[i+1];pts[i]=(x,y,math.atan2(b[1]-y,b[0]-x))
        g=GlobalPathController(pts)
        f=Frame(EgoState(445.0485,-18.1634,0,.496539,0,0),[],TrafficLightState(0,0))
        step(g,f,0.)
        self.assertFalse(g.local_path_rejected)

    def test_rejected_candidate_does_not_force_stop_on_clear_route(self):
        from unittest.mock import patch
        from controller import GlobalPathController,step
        from hlvtd_client import Frame,EgoState,TrafficLightState
        g=GlobalPathController([(i*2.,0.,0.) for i in range(100)])
        f=Frame(EgoState(0,0,0,0,0,0),[],TrafficLightState(0,0))
        with patch('controller.local_path_feasible',return_value=False):
            _,acc,_,dbg=step(g,f,0.)
        self.assertGreater(acc,0)
        self.assertGreater(dbg.target_speed_mps,0)
        self.assertEqual(dbg.active_event,'GLOBAL_PATH_FALLBACK')
        self.assertIsNone(dbg.local_conflict_distance_m)
        self.assertNotIn('pathRejected',g.accel_candidates)
    def test_fallback_keeps_real_obstacle_braking(self):
        from unittest.mock import patch
        from controller import GlobalPathController,step
        from hlvtd_client import Frame,EgoState,TrafficLightState
        g=GlobalPathController([(i*2.,0.,0.) for i in range(100)])
        f=Frame(EgoState(0,0,0,0,0,0),[],TrafficLightState(0,0))
        with patch('controller.local_path_feasible',return_value=False), patch('controller.build_local_path',return_value=([(0.,0.,0.),(2.,0.,0.),(4.,0.,0.)],None,4.)):
            _,acc,_,dbg=step(g,f,5.)
        self.assertLess(acc,0)
        self.assertEqual(dbg.local_conflict_distance_m,4.)
