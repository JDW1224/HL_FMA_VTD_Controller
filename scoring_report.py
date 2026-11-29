import json,os
import rulebook
OUT=os.environ.get("HLVTD_AGENT_DIR","/tmp/hlvtd_agents")
def result():
 rows=[]
 try:
  with open(os.path.join(OUT,"findings.jsonl"),encoding="utf-8") as stream:
   lines=stream.readlines()
  for line in lines:
   try:rows.append(json.loads(line))
   except ValueError:pass
 except OSError:pass
 events=[];warnings=[];seen=set()
 for r in rows:
  cls=rulebook.classify(r.get("rule",""))
  if cls is None:warnings.append(r);continue
  key=(r.get("runId"),r.get("agent"),r.get("eventId",r.get("t")),r.get("rule"))
  if key in seen:continue
  seen.add(key);events.append(dict(r,**cls))
 items=[]
 for n,(name,criterion,owner) in rulebook.ITEMS.items():
  ev=[e for e in events if e["item"]==n]
  severity=("중대" if any(e["severity"]=="중대" for e in ev) else "경미") if ev else None
  points=6 if severity=="중대" else 3 if severity else 0
  items.append(dict(item=n,name=name,criterion=criterion,n=len(ev),severity=severity,points=-points))
 return dict(events=events[-200:],warnings=warnings[-60:],items=items,nEvents=len(events),nWarnings=len(warnings),
             total=-sum(-i["points"] for i in items),scope="one item maximum per scenario run; section scoring excluded",
             limitations=["차로 유지의 유의미한 이탈 수치는 미제공: 경고로만 기록", "보호구역은 지도 30 구간 근사: 붉은 노면 경계 미확정", "좌우회전 및 소등 시간은 개발 진단; 평가표의 확정 감점 기준 아님", "신호는 수신된 선택 신호 기준, 전체 신호 독립 판별 아님", "리스폰은 구간 정보가 없어 진단만 기록", "접촉은 OBB 기하 추정, VTD 공식 접촉 이벤트 아님"])
