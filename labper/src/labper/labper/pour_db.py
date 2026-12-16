# -*- coding: utf-8 -*-
"""붓기 실행 기록을 SQLite 파일에 남김: 실행 전후 병 무게(g)와 결과.

파일: <저장소>/backend/data/pour.db  (환경변수 RD2_POUR_DB 로 바꿀 수 있음, backend/data/ 는 git 에 안 올라감)
표:   pour_runs  실행 1번당 1줄, pour_target_steps  병 붓기 단계마다
컵 붓기 기록은 여기 안 남김: logs/cup_pour*.csv 와 PostgreSQL(csv_rows)에 같은 줄이 들어감 (12-17 사용자: 중복 저장 없앰)
기록이 실패해도 로봇 동작에는 영향을 주지 않음 (오류를 밖으로 내보내지 않고 False 를 돌려줌).
"""
import datetime
import os
import sqlite3

BOTTLES = (("a", "A 병"), ("b", "B 병"), ("recv", "받는 병"))

COLUMNS = """
    run_id      TEXT PRIMARY KEY,   -- pour_move 의 실행ID (runs.csv 와 같음)
    started_at  TEXT,
    ended_at    TEXT,
    auto        INTEGER,
    result      TEXT,               -- 완료 / 중단 / 오류
    error       TEXT,
    total_s     REAL,
    motion_s    REAL,
    tilt_deg    REAL,               -- 붓는 기울기 (pour_move 의 TILT_DEG)
    pour_speed  REAL,               -- 붓는(기울이기/되돌리기) 속도 deg/s (POUR_SLOW)
    hold_s      REAL,               -- 기울인 채 기다리는 시간 s (TILT_HOLD)
    a_robot_g   REAL,               -- 로봇 힘 센서로 어림한 A 병 무게 (든 직후, ±100~200 g)
    b_robot_g   REAL,
    a_robot_gz  REAL,               -- 위아래(Z) 힘 차이만으로 어림한 A 병 무게 (2026-12-12 추가)
    b_robot_gz  REAL,
    carry_speed REAL,               -- 병을 들고 옮기는 직선 속도 mm/s (CARRY)
    a_before_g  REAL, a_after_g  REAL,
    b_before_g  REAL, b_after_g  REAL,
    recv_before_g REAL, recv_after_g REAL,   -- 붓기 전 받는 병은 묻지 않아 보통 비어 있음
    a_poured_g  REAL,               -- A 병 전 - 후
    b_poured_g  REAL,               -- B 병 전 - 후
    recv_gain_g REAL,               -- 받는 병 후 - 전 (전 무게가 없으면 비어 있음)
    note        TEXT,
    est_src     TEXT,               -- pour_target: 빠진 양 판단 기준 (j5 / fz) (2026-12-14 추가)
    j5_g        REAL,               -- J5 1 mNm 당 g
    j5_off      REAL,               -- J5 추정에 더한 g
    est_g       REAL,               -- 세울 때 로봇이 판단한 빠진 양 g (저울 값으로 맞춘 것 포함)
    est_j5_g    REAL,               -- 마지막 단계 J5 만으로 추정한 양 g (j5_g x J5 변화 + j5_off)
    j5_mnm      REAL,               -- 마지막 단계 J5 변화 mNm (0° 기준 대비)
    lift_j5_mnm REAL                -- 병 들 때 J5 변화 mNm (든 뒤 - 빈손)
"""

EXTRA = {"est_src": "TEXT", "j5_g": "REAL", "j5_off": "REAL", "est_g": "REAL", "est_j5_g": "REAL", "j5_mnm": "REAL",
         "lift_j5_mnm": "REAL"}

# pour_target swing 단계마다 1줄 (2026-12-14 추가): 손목 J5 로 잰 양과 저울 값 비교용
STEP_COLUMNS = """
    run_id      TEXT,               -- pour_runs.run_id 와 같음 (target_...)
    step        INTEGER,            -- 몇 번째 붓기
    at          TEXT,
    end_deg     REAL,               -- 이번 단계 끝 각도
    stop_deg    REAL,               -- 실제 멈춘 각도
    est_g       REAL,               -- 판단한 빠진 양 g (저울 맞춤 포함)
    est_src     TEXT,               -- j5 / fz
    est_j5_g    REAL,               -- J5 로 추정한 양 g
    est_fz_g    REAL,               -- Fz 로 추정한 양 g
    j4_mnm      REAL, j5_mnm REAL, j6_mnm REAL,   -- 0° 기준 대비 관절 토크 변화
    scale_g     REAL,               -- 입력한 받는 병 저울 값 (병 포함), 없으면 비어 있음
    scale_poured_g REAL,            -- 저울 - 빈 병 80 g
    PRIMARY KEY (run_id, step)
"""

def _to_pg(kind, row):
    """수집기로 알림 (/labper/record -> PostgreSQL). labper/record_pub.py. 실패해도 조용히"""
    try:
        from labper import record_pub
        record_pub.publish({"send_run": "run", "send_step": "step"}.get(kind, kind), row)
    except Exception:
        pass


def db_path():
    env = os.environ.get("RD2_POUR_DB")
    if env:
        return env
    # 소스(ws_dsr/src/...)든 설치본(ws_dsr/install/...)이든 위로 올라가며 backend 폴더가 있는 저장소를 찾음
    d = os.path.dirname(os.path.realpath(__file__))
    while d != os.path.dirname(d):
        if os.path.isdir(os.path.join(d, "backend")) and os.path.isdir(os.path.join(d, "ws_dsr")):
            return os.path.join(d, "backend", "data", "pour.db")
        d = os.path.dirname(d)
    return os.path.expanduser("~/ws_cobot_pjt/R_D2/backend/data/pour.db")


def ask_weights(when, keys=("a", "b", "recv")):
    """병 무게(g)를 물음 (keys: a, b, recv). 빈칸이면 None. Ctrl+C 는 그대로 올려 보냄"""
    out = {}
    print(f"\n[무게 입력: {when}] 단위 g, 모르면 그냥 Enter", flush=True)
    for key, label in [b for b in BOTTLES if b[0] in keys]:
        while True:
            s = input(f"  {when} {label} 무게 (g): ").strip().replace(",", "")
            if not s:
                out[key] = None
                break
            try:
                out[key] = float(s)
                break
            except ValueError:
                print("  숫자로 입력하세요 (예: 523.5)", flush=True)
    return out


def _diff(a, b):
    return None if a is None or b is None else round(a - b, 2)


def save(run_id, started_at, auto, result, error, total_s, motion_s, before, after, note, tilt_deg=None, pour_speed=None, hold_s=None,
         a_robot_g=None, b_robot_g=None, carry_speed=None, a_robot_gz=None, b_robot_gz=None, extra=None):
    """한 줄 저장. 저장한 파일 경로를 돌려주고, 실패하면 (None, 오류 내용)"""
    before, after = before or {}, after or {}
    g = lambda d, k: d.get(k)
    row = {
        "run_id": run_id, "started_at": started_at,
        "ended_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "auto": int(bool(auto)), "result": result, "error": error,
        "total_s": total_s, "motion_s": motion_s, "tilt_deg": tilt_deg,
        "pour_speed": pour_speed, "hold_s": hold_s,
        "a_robot_g": a_robot_g, "b_robot_g": b_robot_g, "carry_speed": carry_speed,
        "a_robot_gz": a_robot_gz, "b_robot_gz": b_robot_gz,
        "a_before_g": g(before, "a"), "a_after_g": g(after, "a"),
        "b_before_g": g(before, "b"), "b_after_g": g(after, "b"),
        "recv_before_g": g(before, "recv"), "recv_after_g": g(after, "recv"),
        "a_poured_g": _diff(g(before, "a"), g(after, "a")),
        "b_poured_g": _diff(g(before, "b"), g(after, "b")),
        "recv_gain_g": _diff(g(after, "recv"), g(before, "recv")),
        "note": note,
    }
    for k, v in (extra or {}).items():          # pour_target 의 J5 값 등 (EXTRA 에 있는 칸만)
        if k in EXTRA:
            row[k] = None if v == "" else v
    path = db_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with sqlite3.connect(path, timeout=5) as db:
            db.execute(f"CREATE TABLE IF NOT EXISTS pour_runs ({COLUMNS})")
            have = {r[1] for r in db.execute("PRAGMA table_info(pour_runs)")}
            for col in ("tilt_deg", "pour_speed", "hold_s", "a_robot_g", "b_robot_g", "carry_speed", "a_robot_gz", "b_robot_gz"):      # 예전에 만든 파일에 칸 추가
                if col not in have:
                    db.execute(f"ALTER TABLE pour_runs ADD COLUMN {col} REAL")
            for col, typ in EXTRA.items():
                if col not in have:
                    db.execute(f"ALTER TABLE pour_runs ADD COLUMN {col} {typ}")
            names = ", ".join(row)
            db.execute(f"INSERT OR REPLACE INTO pour_runs ({names}) VALUES ({', '.join('?' * len(row))})",
                       list(row.values()))
        _to_pg("send_run", row)
        return path, row
    except (sqlite3.Error, OSError) as e:
        return None, str(e)


def save_step(run_id, step):
    """pour_target 단계 1줄 저장 (step: STEP_COLUMNS 이름의 dict). 실패해도 로봇은 계속 -> (경로 또는 None, 오류)"""
    row = {"run_id": run_id, "at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    row.update({k: (None if v == "" else v) for k, v in step.items()})
    path = db_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with sqlite3.connect(path, timeout=5) as db:
            db.execute(f"CREATE TABLE IF NOT EXISTS pour_target_steps ({STEP_COLUMNS})")
            names = ", ".join(row)
            db.execute(f"INSERT OR REPLACE INTO pour_target_steps ({names}) VALUES ({', '.join('?' * len(row))})",
                       list(row.values()))
        _to_pg("send_step", row)
        return path, None
    except (sqlite3.Error, OSError) as e:
        return None, str(e)
