import os,json,time,socket,struct,subprocess,signal,gzip,urllib.request,shutil
from pathlib import Path
ROOT=Path('/mnt/c/Users/신동준/Downloads/HLVTD_handoff_20260911'); PROJECT=Path('/home/a/hlvtd_controller'); BASE='/home/a/VIRES/VTD.2025.2/Data/Projects/Current/Scenarios/'
def status(**kw):
 tmp=ROOT/'status.tmp';tmp.write_text(json.dumps(dict(t=time.time(),**kw)));tmp.replace(ROOT/'status.json');print(kw,flush=True)
def api(name='state'):
 return json.load(urllib.request.urlopen('http://127.0.0.1:8765/api/'+name,timeout=3))
def scp(xml,wait_init=False):
 s=socket.create_connection(('172.20.10.4',48179),timeout=3);p=xml.encode();s.sendall(struct.pack('<HH64s64sI',40108,1,b'Controller',b'TaskControl',len(p))+p)
 if wait_init:
  s.settimeout(1); end=time.time()+90; data=b''
  while time.time()<end:
   try:data+=s.recv(65536)
   except socket.timeout:continue
   if b'InitDone' in data:break
  (ROOT/'logs/init_latest.log').write_bytes(data)
 s.close()
def kill_servers():
 for d in Path('/proc').iterdir():
  if not d.name.isdigit():continue
  try:
   args=(d/'cmdline').read_bytes().split(b'\0');cwd=(d/'cwd').resolve()
   if b'server.py' in args and cwd==PROJECT:os.kill(int(d.name),signal.SIGINT)
  except (OSError,ProcessLookupError):pass
 time.sleep(2)
results=[]
for n in range(10,15):
 out=ROOT/'logs'/f'v{n}';out.mkdir(exist_ok=True);status(scenario=n,phase='preparing')
 scp('<SimCtrl><Stop/></SimCtrl>');kill_servers()
 scp(f'<SimCtrl><LoadScenario filename="{BASE}HL_FMA_VTD_LivingLab_v{n}.xml"/></SimCtrl>');time.sleep(2)
 scp('<SimCtrl><Init mode="operation"/></SimCtrl>',True)
 env=os.environ.copy();env['HLVTD_AGENT_DIR']=str(out);env['HLVTD_VTD_HOST']='172.20.10.4'
 log=open(out/'server.log','w');server=subprocess.Popen(['python3','-u','server.py','--host','172.20.10.4','--route',f'data/route_pretest_{n}.csv'],cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
 deadline=time.time()+150
 while True:
  if server.poll() is not None:raise RuntimeError('server exited '+str(n))
  try:path=api('path');break
  except Exception:
   if time.time()>deadline:raise RuntimeError('server startup timed out')
   time.sleep(1)
 (out/'path.json').write_text(json.dumps(path,ensure_ascii=False))
 monitors=[]
 for name in ['drive','control','events','clearance','track','signals','rules']:
  f=open(out/(name+'.out'),'w');monitors.append(subprocess.Popen(['python3','-u',str(PROJECT/'agents'/('agent_'+name+'.py'))],cwd=PROJECT,env=env,stdout=f,stderr=subprocess.STDOUT))
 # Give the read-only map evaluators time to initialise before recording.
 time.sleep(55)
 status(scenario=n,phase='ready')
 deadline=time.time()+90
 while True:
  try:
   if json.loads((ROOT/'video_ready.json').read_text())['scenario']==n:break
  except Exception:pass
  if time.time()>deadline:raise RuntimeError('video recorder not ready')
  time.sleep(.5)
 start=time.time();scp('<SimCtrl><Start/></SimCtrl>');status(scenario=n,phase='running',start=start)
 maxidx=0;last_progress=start;lastlive=start; reason='timeout';stats={'maxOffM':0.,'pathRejectedFrames':0,'maxSpeedKmh':0.,'samples':0,'events':{}}; last_t=None
 with gzip.open(out/'telemetry.jsonl.gz','wt') as rec:
  while time.time()-start<900:
   try:s=api()
   except Exception:time.sleep(.2);continue
   if s.get('t')==last_t:time.sleep(.1);continue
   last_t=s.get('t');s['recordedAt']=time.time();rec.write(json.dumps(s,ensure_ascii=False)+'\n');rec.flush()
   d=s.get('debug') or {};idx=d.get('pathProgressIdx',0);v=(s.get('ego') or {}).get('speedEst',0)
   stats['samples']+=1;stats['maxOffM']=max(stats['maxOffM'],abs(d.get('offPathM',0) or 0));stats['maxSpeedKmh']=max(stats['maxSpeedKmh'],v*3.6);stats['pathRejectedFrames']+=bool(d.get('localPathRejected'));e=d.get('activeEvent','');stats['events'][e]=stats['events'].get(e,0)+1
   if idx>maxidx:maxidx=idx;last_progress=time.time()
   if s.get('live'):lastlive=time.time()
   points=path.get('pts',path.get('points',path.get('path',[]))) if isinstance(path,dict) else path
   if points and idx>=len(points)-4 and v<.2:reason='completed';break
   if time.time()-lastlive>20:reason='simulation_ended_or_disconnected';break
   if time.time()-last_progress>150:reason='no_progress_150s';break
   if stats['samples']%100==0:status(scenario=n,phase='running',start=start,idx=idx,speedKmh=round(v*3.6,2),event=e,maxOffM=stats['maxOffM'])
   time.sleep(.1)
 result=dict(scenario=n,start=start,end=time.time(),reason=reason,maxIdx=maxidx,**stats);results.append(result);(out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 status(scenario=n,phase='finished',result=result);scp('<SimCtrl><Stop/></SimCtrl>')
 for m in monitors:
  m.terminate()
 for m in monitors:
  try:m.wait(timeout=5)
  except subprocess.TimeoutExpired:m.kill()
 try:(out/'verdicts.json').write_text(json.dumps(api('verdicts'),ensure_ascii=False))
 except Exception:pass
 for _ in range(120):
  try:
   if json.loads((ROOT/'video_done.json').read_text())['scenario']==n:break
  except Exception:pass
  time.sleep(.5)
(ROOT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));status(phase='all_done')
