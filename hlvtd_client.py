#!/usr/bin/env python3
"""HLVTD 9910 wire protocol: fixed 1109B DataPacket in, 9B CtrlPacket out.
Verified empirically against the running VTD instance (20Hz, no header/count
fields -- see project notes)."""
from __future__ import annotations

import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

EGO_FMT = "<6f"          # x, y, z, heading, pitch, roll
OBJ_FMT = "<I8f"         # id, x, y, z, heading, speed, length, width, height
TL_FMT = "<iB"           # id, state
CTRL_FMT = "<ffB"        # steering(rad), targetAccel(m/s^2), turnSignal(0/1/2)

OBJ_SIZE = struct.calcsize(OBJ_FMT)
PKT_SIZE = struct.calcsize(EGO_FMT) + OBJ_SIZE * 30 + struct.calcsize(TL_FMT)

TL_STATE_NAMES = {0: "UNASSIGNED", 1: "RED", 2: "YELLOW", 3: "GREEN",
                   4: "LEFT_ARROW", 5: "GREEN_LEFT", 6: "FLASHING"}


@dataclass
class ObjectState:
    id: int
    x: float
    y: float
    z: float
    heading: float
    speed: float
    length: float
    width: float
    height: float

    @property
    def kind_guess(self) -> str:
        # No explicit type field on the wire -- fall back to a size
        # heuristic. Width alone conflated two very different things: a
        # narrow-footprint object that's also SHORT (~0.3m here, a normal
        # traffic-cone height) is a cone/channelizer/prop marking a work
        # zone, not a person -- verified live, a row of 12 stationary
        # objects (all width=0.3, height=0.32) rendered as "pedestrian_or_
        # cyclist" were actually cones. A real pedestrian or cyclist is
        # narrow too, but stands roughly person-height, not cone-height.
        if self.width < 1.0 and self.height < 1.0:
            return "cone_or_prop"
        if self.width < 1.0:
            return "pedestrian_or_cyclist"
        return "vehicle"


@dataclass
class TrafficLightState:
    id: int
    state: int

    @property
    def state_name(self) -> str:
        return TL_STATE_NAMES.get(self.state, f"UNKNOWN({self.state})")


@dataclass
class EgoState:
    x: float
    y: float
    z: float
    heading: float
    pitch: float
    roll: float


@dataclass
class Frame:
    ego: EgoState
    objects: List[ObjectState]
    traffic_light: TrafficLightState
    t_recv: float = field(default_factory=time.monotonic)
    # Count of packets received on this connection. One packet is one
    # simulation step, so a difference in seq is elapsed SIM time in steps --
    # the only clock this protocol offers, since it carries no timestamp.
    # t_recv is wall arrival time, which network jitter makes useless as a
    # time base (see server.EgoSpeedEstimator). Consumers that poll
    # latest_frame skip frames during a burst, so seq can jump by more
    # than 1 between the frames they actually observe.
    seq: int = 0


def parse_packet(pkt: bytes, seq: int = 0) -> Frame:
    ex, ey, ez, eh, ep, er = struct.unpack_from(EGO_FMT, pkt, 0)
    ego = EgoState(ex, ey, ez, eh, ep, er)
    objs = []
    off = struct.calcsize(EGO_FMT)
    for _ in range(30):
        oid, x, y, z, heading, speed, length, width, height = struct.unpack_from(OBJ_FMT, pkt, off)
        if oid != 0:
            objs.append(ObjectState(oid, x, y, z, heading, speed, length, width, height))
        off += OBJ_SIZE
    tl_id, tl_state = struct.unpack_from(TL_FMT, pkt, off)
    tl = TrafficLightState(tl_id, tl_state)
    return Frame(ego=ego, objects=objs, traffic_light=tl, seq=seq)


def pack_control(steering: float, target_accel: float, turn_signal: int) -> bytes:
    return struct.pack(CTRL_FMT, steering, target_accel, turn_signal)


class HlvtdClient:
    """Background TCP bridge: recv DataPacket -> self.latest_frame, and send
    whatever control the caller last set via set_control()."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9910, send_hz: float = 20.0):
        self.host = host
        self.port = port
        self.send_interval = 1.0 / send_hz
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._control = (0.0, 0.0, 0)
        self.latest_frame: Optional[Frame] = None
        self.connected = False
        self._stop = threading.Event()
        self._recv_thread: Optional[threading.Thread] = None
        self._send_thread: Optional[threading.Thread] = None

    def set_control(self, steering: float, target_accel: float, turn_signal: int) -> None:
        with self._lock:
            self._control = (steering, target_accel, turn_signal)

    def start(self) -> None:
        self._stop.clear()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.settimeout(5.0)
        self._sock.connect((self.host, self.port))
        self._sock.settimeout(1.0)
        self.connected = True
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._send_thread = threading.Thread(target=self._send_loop, daemon=True)
        self._recv_thread.start()
        self._send_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
        self.connected = False

    def _recv_loop(self) -> None:
        buf = bytearray()
        seq = 0
        while not self._stop.is_set():
            try:
                data = self._sock.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                break
            buf.extend(data)
            while len(buf) >= PKT_SIZE:
                pkt = bytes(buf[:PKT_SIZE])
                del buf[:PKT_SIZE]
                seq += 1
                self.latest_frame = parse_packet(pkt, seq)
        self.connected = False

    def _send_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                steering, accel, signal = self._control
            try:
                self._sock.sendall(pack_control(steering, accel, signal))
            except OSError:
                break
            time.sleep(self.send_interval)
