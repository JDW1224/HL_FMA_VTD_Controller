"""User-supplied evaluation table and operator clarifications.
OBB is the basis for boundary violations; there is no centre-line avoidance
exception. A stop distance of exactly 2 m is MINOR. With sections excluded,
this development scorer counts each item at its highest severity once/run.
Unspecified lane-departure thresholds and indicator cancellation timing are
not invented as official penalties.
"""

MINOR = "경미"
MAJOR = "중대"

# item number -> (name, severity rule as written, which agent measures it)
ITEMS = {
    1: ("제한속도 준수",
        "초과 1km/h 이하: 허용 / 1~20km/h: 경미 / 20km/h 초과: 중대",
        "control"),
    2: ("보호구역 속도 준수",
        "1km/h 이하: 허용 / 1km/h 초과: 경미 / 5km/h 초과: 중대 "
        "(후륜축 기준, 붉은색 노면을 보호구역으로 간주)",
        "control"),
    3: ("차로 유지",
        "유의미한 이탈 1회: 경미 / 2회: 중대 (거리·시간 수치 미제공)",
        "rules"),
    4: ("중앙선 침범·우측통행",
        "중앙선을 0.6m 이상, 0.6초 이상 지속 침범: 중대",
        "clearance"),
    5: ("보도 침범",
        "보도를 0.5m 이상, 0.3초 이상 지속 침범: 중대",
        "clearance"),
    6: ("실선 차로 변경",
        "1회: 경미 / 2회: 중대",
        "events"),
    7: ("적색신호 정지",
        "범퍼 기준 정지선 2m 미만에서 0.5초 이상 정지가 정상 / "
        "정지 위치가 2m 이상: 경미 / 정지선 통과·무정차: 중대",
        "events"),
    8: ("녹색신호 통과",
        "정지선 30m 이내에서 이유 없는 정차 5초 이상: 경미 / 10초 이상: 중대",
        "drive"),
    9: ("적색점멸 일시정지",
        "범퍼 기준 정지선 2m 이내에서 0.5초 이상 1회 이상 정지 필요 / "
        "무정차 통과: 중대",
        "events"),
    10: ("보행자 대응",
         "보행자 검출 후 무정차 통과, 또는 횡단을 마칠 때까지 미정차: 중대",
         "events"),
    11: ("장애물 대응", "장애물 충돌: 경미", "clearance"),
    12: ("횡단보도 정차 금지",
         "1km/h 이하로 3초 이상 횡단보도 위 정지 (후륜축 기준): 경미",
         "rules"),
    13: ("차로 변경 방향지시등", "차로 변경 시 3초 내 미점등: 경미", "events"),
    14: ("도로 이용자 충돌", "차량·보행자와 접촉: 중대", "clearance"),
    15: ("리스폰",
         "구간별 1회 허용, 이후 1회당 -6점 누적",
         "sim"),
}

# the rule strings the agents emit -> (item number, severity)
#
# Agents were written before this table existed and name their findings in
# their own terms; this is the join. Anything not listed is a WARNING the
# agents raise so a violation can be seen coming -- useful to look at, not a
# violation.
FINDING_MAP = {
    "rule 1 minor": (1, MINOR),
    "rule 1 major": (1, MAJOR),
    "rule 2 minor": (2, MINOR),
    "rule 2 major": (2, MAJOR),
    "rule 3 minor": (3, MINOR),
    "rule 3 major": (3, MAJOR),
    "rule 4 major": (4, MAJOR),
    "rule 5 major": (5, MAJOR),
    "rule 6 minor": (6, MINOR),
    "rule 6 major": (6, MAJOR),
    "rule 7 minor": (7, MINOR),
    "rule 7 major": (7, MAJOR),
    "rule 8 minor": (8, MINOR),
    "rule 8 major": (8, MAJOR),
    "rule 9 major": (9, MAJOR),
    "rule 10 major": (10, MAJOR),
    "rule 11 minor": (11, MINOR),
    "rule 12 minor": (12, MINOR),
    "rule 13 minor": (13, MINOR),
    "rule 14 major": (14, MAJOR),
    "rule 15 respawn": (15, MAJOR),
}


def classify(rule: str):
    """(item number, name, severity, the notice's own wording) or None."""
    hit = FINDING_MAP.get(rule)
    if hit is None:
        return None
    n, sev = hit
    name, text, _agent = ITEMS[n]
    return {"item": n, "name": name, "severity": sev, "criterion": text}
