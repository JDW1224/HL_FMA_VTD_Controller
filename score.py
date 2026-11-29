#!/usr/bin/env python3
"""Development scoring: per-item maximum severity, one scenario run."""
import sys
from scoring_report import result
if __name__=="__main__":
 if "--reset" in sys.argv:
  raise SystemExit("실행 중 삭제 금지: 전체 시작 스크립트로 새 채점 세션을 시작하세요.")
 r=result();print("개발용 채점 (시나리오 실행별 항목당 최고 등급 1회, 구간 제외)")
 for i in r["items"]:
  if i["n"]:print(f'{i["item"]}. {i["name"]}: {i["severity"]} {i["points"]}점 (관측 {i["n"]}건)')
 print(f'총 감점 {r["total"]}점')
 print("미판정/가정: " + " / ".join(r["limitations"]))
