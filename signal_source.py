"""Read-only RDB signal feed and route-relative stop-line selection."""
import socket,struct,threading,time,math
from dataclasses import replace
from hlvtd_client import TrafficLightState

def phase_state(position, phases):
    acc=0.0
    for duration,kind in phases:
        acc+=duration
        if position < acc+1e-6:
            return {1:1,2:1,3:3,4:4,5:2,6:6}.get(kind,0)
    return 0

class SignalFeed:
    def __init__(self,host,stop,signal_types=None):
        self.signal_types=signal_types or {}
        self.host=host;self.stop=stop;self.states={};self.lock=threading.Lock();self.sim_time=None
        threading.Thread(target=self.run,daemon=True).start()
    def get(self,cid):
        with self.lock:return self.states.get(cid)
    def ingest(self,msg):
        magic,version,hs,ds,frame,sim=struct.unpack_from('<HHIIId',msg)
        updates={};pos=hs
        while pos+16<=len(msg):
            eh,ed,es,pid,flags=struct.unpack_from('<IIIHH',msg,pos)
            if eh<16 or pos+eh+ed>len(msg):break
            if pid==27 and flags&1 and es>=28:
                for k in range(pos+eh,pos+eh+ed,es):
                    if k+es>pos+eh+ed:break
                    lid,state,mask=struct.unpack_from('<ifI',msg,k)
                    cid,cycle,np=struct.unpack_from('<ifH',msg,k+12)
                    phases=[struct.unpack_from('<fB',msg,k+28+j*8) for j in range(min(np,(es-28)//8))]
                    value=phase_state(state,phases)
                    # GO_EXCL is not itself a left arrow: use the map head type.
                    typ,sub=self.signal_types.get(lid,(None,None))
                    if typ == '1000012':
                        if value in (3,4):value=4 if sub=='10' else 3
                        if value==6:value=1  # ambiguous blinking must not grant passage
                        updates[cid]=(value if value else 1,time.monotonic(),sim)
            pos+=eh+ed
        with self.lock:
            if self.sim_time is not None and sim<self.sim_time:self.states.clear()
            self.sim_time=sim;self.states.update(updates)
    def run(self):
        while not self.stop.is_set():
            try:
                with socket.create_connection((self.host,48190),3) as sock:
                    sock.settimeout(1);buf=b''
                    while not self.stop.is_set():
                        try:data=sock.recv(262144)
                        except socket.timeout:continue
                        if not data:break
                        buf+=data
                        while len(buf)>=24:
                            magic,ver,hs,ds,fn,sim=struct.unpack_from('<HHIIId',buf)
                            if magic!=35712 or hs<24 or hs+ds>100000000:raise ValueError('RDB header')
                            if len(buf)<hs+ds:break
                            self.ingest(buf[:hs+ds]);buf=buf[hs+ds:]
            except (OSError,ValueError,struct.error):self.stop.wait(1)

class RouteSignals:
    def __init__(self,m,gpc,feed):
        self.feed=feed;self.gpc=gpc;self.map=m;self.stops=[];self.active=None;self.last_idx=None
        self.controller_stop_points={}
        self.arc=[0.0]
        for a,b in zip(gpc.path,gpc.path[1:]):self.arc.append(self.arc[-1]+math.hypot(b[0]-a[0],b[1]-a[1]))
        self.arrows={}
        for cid,members in m.controllers.items():
            heads=[sid for sid in members if m.signal_types.get(sid,(None,None))[0]=='1000012']
            for sid in heads:
                xy=m.signal_xy(sid)
                if xy is None:continue
                sl=m.nearest_stop_line(*xy)
                if sl is None:continue
                pt=(sl['x'],sl['y']);hdg=sl['hdg']
                self.controller_stop_points[cid]=pt
                arrow=m.signal_types[sid][1]=='10'
                self.arrows[cid]=arrow
                matches=[]
                for i,(x,y,h) in enumerate(gpc.path):
                    if math.hypot(x-pt[0],y-pt[1])>12.0:continue
                    if abs(math.atan2(math.sin(h-hdg),math.cos(h-hdg)))>math.pi/3:continue
                    if not m.controller_allows_lane(cid,gpc.road_at(i),gpc.lane_at(i)):continue
                    matches.append(i)
                groups=[]
                for i in matches:
                    if groups and i==groups[-1][-1]+1:groups[-1].append(i)
                    else:groups.append([i])
                for group in groups:
                    i=min(group,key=lambda j:math.hypot(gpc.path[j][0]-pt[0],gpc.path[j][1]-pt[1]))
                    x,y,h=gpc.path[i]
                    along=((pt[0]-x)*math.cos(hdg)+(pt[1]-y)*math.sin(hdg))/math.cos(h-hdg)
                    projected=(x+along*math.cos(h),y+along*math.sin(h))
                    self.stops.append((i,cid,projected))
        # Select the dedicated arrow for a left turn, the circular head for
        # straight travel. Different lamp controllers can share a stop line.
        selected=[]
        for q in self.stops:
            i,cid,pt=q
            nearby=[r for r in self.stops if abs(self.arc[r[0]]-self.arc[i])<8]
            turn=next((x for x in gpc.maneuvers if x.kind=='TURN' and
                       -5 <= self.arc[x.start_idx]-self.arc[i] <= 25),None)
            want_arrow=turn is not None and turn.direction=='LEFT'
            if any(self.arrows[r[1]]==want_arrow for r in nearby) and self.arrows[cid]!=want_arrow:continue
            selected.append(q)
        self.stops=selected
        self.stops.sort()
    def select(self,frame):
        idx=self.gpc._closest_idx(frame.ego.x,frame.ego.y,frame.ego.heading)
        if self.last_idx is not None and abs(idx-self.last_idx)>80:self.active=None
        self.last_idx=idx
        if self.active and self.arc[idx]>self.arc[self.active[0]]+6:self.active=None
        candidates=[q for q in self.stops if -2<=self.arc[q[0]]-self.arc[idx]<=90]
        if self.active is None and candidates:self.active=min(candidates,key=lambda q:abs(self.arc[q[0]]-self.arc[idx]))
        if self.active is None:return frame,{'signalSource':'BRIDGE','bridgeTrafficLight':{'id':frame.traffic_light.id,'state':frame.traffic_light.state}}
        _,cid,pt=self.active;raw=self.feed.get(cid);age=None if raw is None else time.monotonic()-raw[1]
        fresh=age is not None and age<1.0
        value=raw[0] if fresh else 1
        source='RDB' if fresh else 'RDB_STALE_STOP'
        # The phase RDB stream can stay connected while omitting one controller.
        # In that case VTD's normal bridge is still a valid live source, but only
        # accept it when its controller belongs to this same physical stop line.
        # This prevents an unrelated nearby green from releasing the car.
        if not fresh:
            bridge_id=frame.traffic_light.id
            bridge_pt=self.controller_stop_points.get(bridge_id)
            same_stop=(bridge_pt is not None and
                       math.hypot(bridge_pt[0]-pt[0],bridge_pt[1]-pt[1])<=8.0)
            want_arrow=self.arrows.get(cid,False)
            bridge_value=frame.traffic_light.state
            go_compatible=(bridge_value in ((4,5) if want_arrow else (3,5)))
            if same_stop and go_compatible:
                value=bridge_value
                source='BRIDGE_SAME_STOP_FALLBACK'
        info={'signalSource':source,'signalRawAgeS':age,'signalControllerId':cid,'signalStopPoint':pt,'bridgeTrafficLight':{'id':frame.traffic_light.id,'state':frame.traffic_light.state}}
        return replace(frame,traffic_light=TrafficLightState(cid,value)),info
