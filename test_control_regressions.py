import math, time, unittest, struct, threading
from unittest.mock import patch
from types import SimpleNamespace
from controller import GlobalPathController, acc_accel, build_local_path, local_curve_speed_cap, _shift_now, step
from hlvtd_client import EgoState, Frame, TrafficLightState
from signal_source import SignalFeed, RouteSignals
from turn_signal_controller import PathTurnSignalPlanner
from route_loader import _missing_dense_lane_changes

class ControlRegressionTests(unittest.TestCase):
    def test_stopped_lead_approach_reaches_trigger_without_gap_overshoot(self):
        for speed,gap in [(4.1/3.6,10.6),(8.,30.),(13.,45.),(0.,20.)]:
            trigger_time=None
            for tick in range(4000):
                new_speed=max(0.,speed+acc_accel(speed,gap,0.)*.02)
                gap-=(speed+new_speed)*.01
                speed=new_speed
                self.assertGreaterEqual(gap,3.99)
                if gap<=5. and trigger_time is None:
                    trigger_time=(tick+1)*.02
            self.assertIsNotNone(trigger_time)
            self.assertLess(trigger_time,10.)
            self.assertLess(gap,4.01)
    def test_moving_lead_keeps_existing_following(self):
        for speed,gap,lead in [(3.,15.,1.),(6.,20.,6.),(8.,25.,4.)]:
            ordinary=.18*(gap-4.-1.6*speed)+.9*(lead-speed)
            bound=(math.sqrt(lead*lead+5.*max(0.,gap-4.))-speed)/.5
            self.assertAlmostEqual(acc_accel(speed,gap,lead),max(-6.,min(2.,ordinary,bound)))
    def test_lane_change_before_connector_is_recovered(self):
        path=[(float(i),0.,0.) for i in range(30)]
        roads=['429']*21+['604']*9
        lanes=[1]*20+[2]+[-1]*9
        recovered=_missing_dense_lane_changes(path,roads,lanes,[],2.)
        self.assertEqual(len(recovered),1)
        self.assertEqual(recovered[0].direction,'LEFT')
        self.assertEqual((recovered[0].start_idx,recovered[0].end_idx),(8,20))

    def test_acc_crawl_accelerates(self):
        self.assertGreater(acc_accel(.2/3.6,20,0),1)
        self.assertGreater(acc_accel(.2/3.6,10,0),0)
    def test_acc_stopped_lead_converges(self):
        for initial_speed,gap in [(0,20),(8,30),(13,45),(.2/3.6,12)]:
            speed=initial_speed;minimum=gap
            for _ in range(4000):
                accel=acc_accel(speed,gap,0)
                new_speed=max(0,speed+accel*.02)
                gap-=(speed+new_speed)*.01;speed=new_speed;minimum=min(minimum,gap)
            self.assertGreater(minimum,3.8)
            self.assertLess(gap,4.1)
            self.assertLess(speed,.01)
    def test_side_latches_even_if_obstacle_changes(self):
        g=GlobalPathController([(i,0,0) for i in range(50)])
        g.overtaking=True
        with patch('controller._overtake_shift',side_effect=[3.2,-3.2]) as pick:
            self.assertEqual(_shift_now(g,0,[],None),3.2)
            self.assertEqual(_shift_now(g,2,[],None),3.2)
            self.assertEqual(pick.call_count,1)
    def test_shift_persists_without_visible_objects(self):
        p=[(i*2.,0.,0.) for i in range(40)]
        pts,_,_=build_local_path(p,0,[],ego_pose=(0,1.5,0),lane_shift=3.2,speed_mps=5)
        self.assertEqual(pts[0][:2],(0,1.5))
        self.assertLess(abs(pts[1][1]-1.5),.15)
        self.assertAlmostEqual(pts[-1][1],3.2)
    def test_curve_speed_and_global_ceiling(self):
        straight=[(i*2,0,0) for i in range(40)]
        circle=[(10*math.sin(i*.1),10*(1-math.cos(i*.1)),i*.1) for i in range(30)]
        self.assertTrue(math.isinf(local_curve_speed_cap(straight)))
        self.assertAlmostEqual(local_curve_speed_cap(circle),math.sqrt(18),places=5)
        g=GlobalPathController(straight,speed_limits=[3.]*40)
        f=Frame(EgoState(0,0,0,0,0,0),[],TrafficLightState(0,0))
        _,_,_,dbg=step(g,f,2)
        self.assertLessEqual(dbg.target_speed_mps,3)
    def test_curve_cap_ignores_centimetre_anchor_noise(self):
        p=[(1.99,.01,0)]+[(i*2.,0,0) for i in range(1,25)]
        self.assertGreater(local_curve_speed_cap(p),15)
    def test_bend_and_nudge_do_not_indicate(self):
        p=[(i,3*math.sin(i/25),0) for i in range(100)]
        planner=PathTurnSignalPlanner()
        for tick in range(30):
            value=planner.update(speed_mps=5,path=p,cursor=0,maneuvers=[],
                local_path=[(x,y+3,0) for x,y,_ in p[:30]],local_path_start_idx=0,
                lane_change_intent=False,ego_pose=p[0],now_s=tick*.1)
            self.assertEqual(value,0)
    def test_explicit_local_lane_change_indicates(self):
        p=[(i*2.,0,0) for i in range(50)]
        local,_,_=build_local_path(p,0,[],ego_pose=(0,0,0),lane_shift=3.2,speed_mps=5)
        planner=PathTurnSignalPlanner()
        for tick in range(20):
            value=planner.update(speed_mps=5,path=p,cursor=0,maneuvers=[],
                local_path=local,local_path_start_idx=0,lane_change_intent=True,
                ego_pose=(0,0,0),now_s=tick*.1)
        self.assertNotEqual(value,0)
    def test_finished_pass_holds_lane_without_one_tick_snap(self):
        p=[(i*2.,0,0) for i in range(100)]
        g=GlobalPathController(p,adjacent=[(3.2,None)]*100,
            own_side=[(5,-2)]*100,own_lane=[(1.6,-1.6)]*100,change_ok=[True]*100)
        g.overtaking=False;g._overtaking_was=True;g._committed_shift=3.2
        f=Frame(EgoState(0,3.2,0,0,0,0),[],TrafficLightState(0,0))
        _,_,_,dbg=step(g,f,3)
        self.assertEqual(g._lane_hold,3.2)
        self.assertGreater(dbg.local_path[1][1],3.)
    def test_rdb_packet_decoding(self):
        feed=SignalFeed.__new__(SignalFeed);feed.states={};feed.lock=threading.Lock();feed.sim_time=None
        feed.signal_types={665:('1000012','-1')}
        def packet(position):
            phases=b''.join(struct.pack('<fB3x',d,k) for d,k in [(.5,1),(.4,3),(.1,5)])
            data=struct.pack('<ifIifH2xI',665,position,0,213,30.,3,len(phases))+phases
            entry=struct.pack('<IIIHH',16,len(data),len(data),27,1)+data
            return struct.pack('<HHIIId',35712,1,24,len(entry),1,1.)+entry
        feed.ingest(packet(.2));self.assertEqual(feed.get(213)[0],1)
        feed.ingest(packet(.7));self.assertEqual(feed.get(213)[0],3)
    def test_red_does_not_disappear_with_bridge_id_zero(self):
        g=GlobalPathController([(i*2.,0.,0.) for i in range(80)])
        s=RouteSignals.__new__(RouteSignals);s.gpc=g;s.arc=[i*2 for i in range(80)]
        s.stops=[(20,213,(40,0))];s.active=None;s.last_idx=None
        value=[1,time.monotonic(),1];s.feed=SimpleNamespace(get=lambda cid:value)
        for x in [10,20,32]:
            f=Frame(EgoState(x,0,0,0,0,0),[],TrafficLightState(0,0))
            out,info=s.select(f);self.assertEqual(out.traffic_light.id,213);self.assertEqual(out.traffic_light.state,1)
        value[0]=3;out,_=s.select(f);self.assertEqual(out.traffic_light.state,3)
        value[1]-=2;out,info=s.select(f);self.assertEqual(out.traffic_light.state,1)
        self.assertEqual(info['signalSource'],'RDB_STALE_STOP')

if __name__=='__main__':unittest.main()
