# HL FMA VTD 자율주행 제어기

2026 HL FMA 대회를 준비하며 개발한 VTD 시뮬레이션용 자율주행 제어기입니다. OpenDRIVE 지도와 경로 CSV로 주행 경로를 생성하고, VTD가 보내는 차량·객체·신호 상태를 바탕으로 조향과 가감속을 결정합니다. 웹 모니터에서 경로와 제어 상태를 확인하고, 별도 진단 모듈로 주행 결과를 검토할 수 있습니다.

## 주요 구성

| 영역 | 코드 | 역할 |
| --- | --- | --- |
| 시뮬레이터 연동 | [`hlvtd_client.py`](hlvtd_client.py), [`server.py`](server.py) | TCP 브리지에서 차량·객체·신호 프레임을 읽고 제어 명령을 전송합니다. |
| 지도·전역 경로 | [`odr_map.py`](odr_map.py), [`route_loader.py`](route_loader.py) | OpenDRIVE 차로 연결 정보와 CSV 경유점을 이용해 전역 경로를 생성합니다. |
| 로컬 경로·제어 | [`controller.py`](controller.py) | 전역 경로를 추종하며 선행차 추종, 장애물 회피, 곡률에 따른 감속, 보행자 양보를 처리합니다. |
| 신호 처리 | [`signal_source.py`](signal_source.py), [`turn_signal_controller.py`](turn_signal_controller.py) | 교통 신호 상태를 선택하고 경로에 맞춰 방향지시등을 제어합니다. |
| 모니터링·진단 | [웹 모니터](static/viewer.html), [`agents/`](agents/), [`score.py`](score.py) | 경로와 차량 상태를 시각화하고, 주행 중 감지한 이벤트를 개발용 점수로 집계합니다. |

## 실행 준비

- Ubuntu 22.04 또는 WSL2에서 Bash, Python 3.10 이상, `curl`, `procps`를 준비합니다. 기본 제어기는 Python 표준 라이브러리를 사용합니다.
- VTD와 대회용 TCP 브리지를 먼저 시작합니다. 브리지 기본 포트는 `9910/TCP`입니다. 기존 유선 구성은 제어기 PC `192.168.50.10/24`, VTD PC `192.168.50.11/24`를 사용했습니다.
- 별도로 받은 OpenDRIVE 지도를 `data/HL_FMA_VTD_LivingLab_clean.xodr`에 두고, 실제 주행 경로 CSV를 준비합니다. [예제 CSV](data/route_example.csv)의 열은 `seq,x,y`입니다. [지도 보정값](data/manual_speed_zones.json)은 대회 지도에 맞춘 설정입니다.

에이전트 실행 스크립트가 참조하는 `~/hlvtd_controller`에 저장소를 둡니다. 아래 VTD 주소와 CSV 경로는 환경에 맞게 바꿉니다.

```bash
git clone https://github.com/JDW1224/HL_FMA_VTD_Controller.git ~/hlvtd_controller
cd ~/hlvtd_controller
./startController.sh 192.168.50.11 /mnt/d/route.csv
```

시작 스크립트는 이전 채점 기록을 보관한 뒤 제어기와 새 채점 세션을 시작합니다. 웹 모니터는 `http://localhost:8765/`에서 열 수 있습니다. 선택형 도로 연결 분석 모듈의 빌드 소스는 [`esmini_rm_bind/`](esmini_rm_bind/)에 있습니다.

```bash
./agents.sh status
./score.py
./stopController.sh
```

## 검증

```bash
python3 -m unittest test_control_regressions test_handoff tests.test_scoring_revision
```

이 스냅샷을 Windows의 Python 3.12에서 검사한 결과 42개 중 39개가 통과했습니다. 추월 후 차로 유지와 대체 경로 회귀 테스트에서 2건이 실패했고, 적색 신호 회귀 테스트에서 1건의 예외가 발생했습니다. VTD 연동과 시나리오 주행은 별도 VTD 환경과 대회 데이터가 필요합니다. 개발용 채점은 지도·객체 정보로 위반을 추정하며, 데이터가 부족한 항목은 미판정으로 남을 수 있습니다.

## 원본 출처

[`tlsrhkr7/HL_FMA_VTD_Controller`](https://github.com/tlsrhkr7/HL_FMA_VTD_Controller)의 [`840e81f` 스냅샷](https://github.com/tlsrhkr7/HL_FMA_VTD_Controller/commit/840e81f5c849d3edc98b9bb837afc1e0d6870f8a)을 가져왔습니다. [다운로드한 원본 ZIP](archive/HL_FMA_VTD_Controller-main.zip)도 함께 보관합니다.
