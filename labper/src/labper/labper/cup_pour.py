# -*- coding: utf-8 -*-
# ============================================================
# cup_pour: 컵으로 붓기 (2026-12-15 사용자: 로봇이 잡아 붓는 통을 병 -> 컵으로, B 자리)
#   시작좌표 -> B 위 -> 똑바로 내려가 컵을 30 N 으로 잡기 -> 240 mm 들기 -> 바로 붓기 위치 (들 때 무게는 안 잼)
#   -> [각도 정하기 -> 기울여 붓기 -> 세우기 -> 저울 값 물음] 반복 -> 컵을 B 자리에 내려놓기
#   잡기·들기·옮기기·내려놓기는 pour_move.run 을 부르고, 기울이기만 이 파일이 함.
#   기울이기: 찌그러져 뾰족해진 쪽(그리퍼 앞쪽)을 받는 통 입구 위에 대고, 입구는 그 자리에 둔 채 컵 뒤쪽을 들어 올려 쏟음 (cup_pose)
#             세운 자세 -> 60° (이동하며) -> 90° -> 고른 각도. 돌아올 때는 60° 만 들러 바로 세움
#   각도는 남은 양을 보고 알아서 정함. 지금까지 간 가장 깊은 각도보다 STEP_MAX(10°) 넘게는 안 됨. 양은 로봇이 J4·J5 토크로 잰 값으로 판단하고, 저울 값을 넣으면 그 값으로 (12-16 사용자)
# !! 로봇과 그리퍼가 움직임. 비상정지 버튼에 손을 두고 실행할 것 !!
#
# [실행] 처음엔 빈 컵으로 길과 미끄러짐부터 볼 것
#   ros2 run labper cup_pour                       받는 병이 180 g (병 포함) 될 때까지 쏟기
#   ros2 run labper cup_pour target=200            target = 다 부은 뒤 받는 병 무게 (g, 병 80 g 포함. 12-16 사용자)
#   ros2 run labper cup_pour site=a                컵을 A 자리에 꽂았을 때 (기본 b, C 자리는 site=c). 옮기는 길이 B 자리 위를 낮게 지나니 B 는 비울 것
#   ros2 run labper cup_pour check=10              붓지 않고 무게만 10 번 재서 얼마나 흔들리는지 봄 (60° 까지 기울였다 세우며 잼). 기록 logs/cup_check.csv
#   ros2 run labper cup_pour up=37                 입구를 더 낮게 (기본 42). 닿으면 up=47 처럼 올림
#   부은 뒤 병까지 잰 값 + Enter = 바로 다음 붓기 (각도는 알아서), r = 관절 값으로 이어 감, q = 끝 (컵을 제자리에 놓음) (12-16 사용자)
# [기록] logs/cup_pour6.csv (붓기마다 한 줄: 컵에 있던 양, 각도, 나온 양. 다음 실행부터 각도를 고치는 데 씀), logs/cup_steps.csv (단계), logs/cup_force.csv (기울이는 중 Fz), 화면 내용은 run_logs/
# ============================================================
import contextlib
import csv
import math
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
import DR_init

from labper import pour_move, run_signal
from labper.cup_shape import CUP_D1, CUP_G, GRIP_DOWN, GRIP_N, GRIP_TO_LIP, SITE
from labper.pour_move import POS_TOL, ROBOT_ID, ROT_TOL, RunLog, append_csv, pos_gap, r2, rot_gap, rot_zyz, stop_robot
from labper.pour_target import EMPTY_G, move_stop, trim_mean

# 붓는 자리: 병 때 자리를 안 쓰고 컵 크기와 받는 통 자리로 계산 (12-15 사용자: 컵 크기가 달라졌으니, 더 내려가고, 찌그러진 쪽이 향하게)
#   두 손가락이 누르면 컵은 그 90° 옆(그리퍼 앞쪽)이 뾰족해짐 -> 그리퍼 앞쪽으로 숙여 부음. 손가락은 컵 양옆이라 받는 통에 안 걸림
TEACH, TEACH_C = [576.91, -173.11, 267.10], 77.8   # 12-16 사용자가 key_move 로 딴 붓는 자리 (손끝 X Y Z, 자세 84.20 -165.85 -93.78 = 컵을 77.8° 숙인 자세). 기울일 때 꼭 지남
LIP_XY = (572.9, -225.2)       # 그 자세에서 계산한 컵 입구의 가장 낮은 점. 기울이는 내내 여기에 둠 (받는 통 가운데 567.55, -228.62 에서 5~6 mm)
LIP_BACK = 0.0                 # 기울이는 내내 입구의 가장 낮은 점을 LIP_XY 보다 이만큼 뒤(그리퍼 쪽)에 둠. 12-16 사용자: 앞으로 움직이며 쏟지 말고 가운데에서 바로 기울여 쏟기 (전에는 21 뒤에서 20 앞으로). 옵션 back=
STAND_BACK = 21.0              # 세우고 있을 때만 이만큼 뒤로 물러나 있음: 가운데에 세우면 계산상 컵 옆면이 받는 통에 닿음
LIP_Z = 187.7                  # 병으로 부을 때(125.8°) 입구 높이 (계산)
LIP_UP = 42.0                  # 컵 입구 높이를 LIP_Z 보다 이만큼 위로 (mm) -> Z 229.7 (12-16 사용자: 통에 닿으면 안 됨 -> 32 에서 1 cm 더 띄움, 계산상 간격 3 -> 13 mm. 09:22 실제 로봇: 32 로 안 닿고 자갈 나옴. 12-16: 12 로 내렸더니 입구 Z 218~212 에서 힘이 450 g 올라 멈춤 -> 사용자: 위로). 12-15 실제 로봇: 입구 Z 214(61°)·192(82°) 에서 닿음
                               # 받는 통 윗면은 약 216~218 로 봄 (힘이 오르기 시작한 높이, 재지 않음). 옵션 up=
STAND_Z = 235.0                # 세운 채 멈추는 손끝 높이 (병 때 281.6, 12-15 사용자: 더 내려가야 -> 250 -> 225, 12-16 사용자: 내려왔을 때 1 cm 위로 -> 235). 컵 바닥은 50 mm 아래. 옵션 stand=
SEG = 15.0                     # MID 부터는 이만큼씩 나눠 기울임 (한 번에 크게 가면 중간에 입구가 내려감)
YAW = -70.0                    # 붓는 방향을 병 때 그리퍼 방향에서 이만큼 돌림 (deg). 0 쪽이면 세울 때 J3 가 한계를 넘고, -80 을 넘으면 앞줄 병에 가까움
PRE, MID = 60.0, 90.0          # 세운 자세에서 바로 가는 각도, 중간에 거치는 각도
PRE_UP = 21.6                  # PRE 에서는 입구를 이만큼 더 위로 (MID 까지 고르게 줄임). TEACH 자세에서 입구 Z 238.5 가 되는 값
FIRST, FIRST_MAX, STEP_MAX, MAX = 90.0, 120.0, 10.0, 135.0   # 첫 추천 각도 (12-16: 09:13 110° 에서 안 나오고 09:22 112° 쯤에서 쏟아짐, 09:27 은 110° 에서 182 g 이 다 나옴, 09:34 는 100° 에서도 다 나옴 -> 90 부터 2° 씩), 처음에 넣을 수 있는 가장 큰 각도, 그 뒤 한 번에 더 갈 수 있는 각도, 가장 깊은 각도
TILT_V, MOVE_V, LIN_V, LIN_MOVE = 5.0, 30.0, 20.0, 40.0   # 붓는 회전·옮기는 회전 (deg/s), 붓는·옮기는 손끝 속도 (mm/s)
GRAB_C_J = [-10.8, 45.4, 118.1, -9.2, -72.9, 93.1]      # C 자리 (모형으로 계산한 값, 12-16)
GRAB_J = [10.8, 45.55, 117.74, 13.5, -72.97, 86.4]   # B 자리에서 컵을 잡을 때 관절값 (실제 로봇 기록)
GUARD, GUARD_T = 120.0, 0.5    # 기울이는 중 Fz 가 GUARD_T 초 사이에 이만큼(g) 갑자기 늘면 멈추고 돌아옴 (닿음·한꺼번에 나옴)
GUARD_ALL = 400.0              # 서서히 늘어도 이만큼(g) 넘으면 멈춤. 자세가 바뀌면 Fz 가 저절로 밀림: 12-15 21:36 자갈 든 컵이 70° 에서 두 번 잘못 멈춤
SLIP = 4.0                     # 잡은 폭이 이만큼(mm) 넘게 바뀌면 컵이 움직인 것으로 봄
TOL = 5.0                      # 목표까지 이만큼 이하 남으면 끝 (g)
ALONE_MAX = 12                 # 통합 실행에서 컵 하나를 붓는 최대 횟수
GO = 2.0                       # 무게를 넣은 뒤 움직이기 전 여유 (s)
GOAL_ERR = 5.0                 # 저울 값과 관절 값 차이의 목표 (g, 12-16 사용자)
SLOW_FROM, SLOW_V, SLOW_LIN = 105.0, 2.0, 8.0   # 이 각도보다 깊은 곳은 갈 때도 올 때도 천천히 (deg/s, mm/s). 가상에서 120° 때 J3 41 deg/s 로 급했음
RET_V, RET_LIN = 10.0, 15.0     # 쏟은 뒤 60° 까지 돌아오는 속도 (deg/s, mm/s). 12-16 컨트롤러 기록: 약 70° 보다 깊으면 특이점 구역(팔이 거의 펴짐) -> 30 deg/s 로 오면 소리가 남
NEAR = 5.0                     # 기울이는 중 목표 앞 이만큼(mm, deg) 안에서 서면 오류로 안 보고 진행. 12-16 09:22 팔이 갈 수 있는 끝(115°)에서 2.7 앞에 서서 오류로 끝남
# 12-16 실제 (30 N, 컵 안 자갈 약 180 g) 첫 붓기: 90° 20·24 g, 94.9° 77 g, 100° 160·130·124 g -> 직선
G90, SLOPE, SHORT = 21.6, 11.6, 0.35   # 90° 에서 나오는 양 (g), 1° 에 더 나오는 양 (g), 첫 붓기는 목표의 이 비율만큼(적어도 15 g) 모자라게 (같은 각도라도 ±20 g 다름)
AGAIN = 20.0                   # 세웠다가 같은 각도로 다시 기울이면 또 나오는 양 (g). 12-16 10:41 저울: 94.6° 뒤 1.3° 얕게 해서 4 g -> 4 + 1.3 x 11.6 = 19 (전에는 30)
STAGES = ((40.0, 0.8, 3.0), (20.0, 0.8, 1.5), (10.0, 0.8, 0.8), (-1e9, 0.8, 0.6))   # (남은 양 g 이 이보다 많으면, 그중 이만큼 나오게, 한 번에 올리는 최대 각도)
CUP_STD = 180.0                # 위 값들을 잰 때 컵에 담긴 자갈 (g, 어림). 이보다 많이 담으면 첫 붓기에서 그만큼 더 나온다고 봄
RECORDS = ("cup_pour5.csv", "cup_pour6.csv")   # 저울 값이 있는 붓기 기록 (6 부터 컵에 있던 양도 남김)
WAIT, MEAS = 0.5, 2.0          # 로봇으로 무게 재기: 세운 채 멈춰서 적어도 이만큼 기다림, 안정된 뒤 읽는 시간 (s). 까딱하지 않음 (12-16 사용자)
CALM, CALM_MAX = 3.0, 2.5      # 안정 판단: 최근 0.5 초 평균이 그 앞 0.5 초와 이만큼(g) 안이면 안정. 최대 기다리는 시간 (s) (12-16 사용자: 너무 길다 -> 1 g·10 초에서 줄임)
SCALE = (0.31, 0.16, 5.0)      # 기록이 적을 때 쓰는 관절 -> 저울 환산: J4 배율, J5 배율 (g/mNm), 상수 (g)
J45 = (224.19, 216.25, 90.0)   # J4, J5 변화 (mNm), 저울로 잰 자갈 (g): 10:23 실행. 파일에는 저울 값이 없어서 여기 둠
G = 9.80665


def ahead(pos):
    """세운 자세에서 그리퍼가 향하는 수평 방향 (붓는 방향)"""
    r = rot_zyz(*pos[3:6])
    n = math.hypot(r[0][2], r[1][2])
    return r[0][2] / n, r[1][2] / n


def tilt(pos, c):
    """세운 자세를 그리퍼 앞쪽으로 c° 숙인 자세각 (A, B, C)"""
    fx, fy = ahead(pos)
    kx, ky, s, v = -fy, fx, math.sin(math.radians(c)), 1.0 - math.cos(math.radians(c))
    k = [[v * kx * kx + 1 - v, v * kx * ky, s * ky], [v * kx * ky, v * ky * ky + 1 - v, -s * kx], [-s * ky, s * kx, 1 - v]]
    r0 = rot_zyz(*pos[3:6])
    r = [[sum(k[i][m] * r0[m][j] for m in range(3)) for j in range(3)] for i in range(3)]
    return [math.degrees(v) for v in (math.atan2(r[1][2], r[0][2]), math.acos(max(-1.0, min(1.0, r[2][2]))),
                                      math.atan2(r[2][1], -r[2][0]))]


def cup_lip(pos, c, length, radius=CUP_D1 / 2):
    """앞으로 c° 숙였을 때 손끝에서 본 컵 입구의 가장 낮은 점 (베이스 기준 mm)"""
    fx, fy = ahead(pos)
    s, k = math.sin(math.radians(c)), math.cos(math.radians(c))
    out = length * s + radius * k
    return [out * fx, out * fy, length * k - radius * s]


def cup_pose(pos, c, length):
    """컵을 c° 숙인 자세 (c >= PRE). 입구의 가장 낮은 점이 늘 받는 통 위 같은 자리에 오게"""
    fx, fy = ahead(pos)
    up = LIP_UP + PRE_UP * max(0.0, min(1.0, (MID - c) / (MID - PRE)))
    target = [LIP_XY[0] - LIP_BACK * fx, LIP_XY[1] - LIP_BACK * fy, LIP_Z + up]
    return [t - o for t, o in zip(target, cup_lip(pos, c, length))] + tilt(pos, c)


def stand(yaw, length):
    """붓기 전후에 컵을 세우고 있는 자리 (posx): PRE 자세 자리에서 뒤로 물러난 곳"""
    a = list(pour_move.POUR_X)
    a[3] += yaw
    (fx, fy), x, d = ahead(a), cup_pose(a, PRE, length), STAND_BACK - LIP_BACK
    return [x[0] - d * fx, x[1] - d * fy, STAND_Z] + a[3:]


def way(pos, c, length):
    """세운 자세에서 c° 까지 거치는 자세들 [(각도, posx)]"""
    cs, v = [PRE] + ([TEACH_C] if c > TEACH_C + 0.5 else []), MID
    while v < c - 0.5:
        cs.append(v)
        v += SEG
    if c > PRE:
        cs.append(c)
    return [(v, cup_pose(pos, v, length)) for v in cs]


def reach(dr, pos, length, top=MAX):
    """컨트롤러 ikin/fkin 으로 갈 수 있는 가장 깊은 각도를 찾음 (움직이지 않음) -> (각도, 막힌 까닭)"""
    from DR_common2 import posj, posx
    q = [float(v) for v in dr.get_current_posj()]
    sol, ok, p0, c0 = int(dr.get_solution_space(posj(q))), 0.0, list(pos), 0.0
    stops = [PRE, MID] + [MID + 5.0 * i for i in range(1, int((top - MID) / 5) + 1)]
    for c in stops:
        p1 = cup_pose(pos, c, length)
        n = max(1, math.ceil((c - c0) / 10.0))
        for i in range(1, n + 1):
            x = [a + (b - a) * i / n for a, b in zip(p0[:3], p1[:3])] + tilt(pos, c0 + (c - c0) * i / n)
            guess = q
            s = [float(v) for v in dr.ikin(posx(x), sol, dr.DR_BASE)]
            s = [v + 360.0 * round((g - v) / 360.0) for v, g in zip(s, guess)]
            back = dr.fkin(posj(s), dr.DR_BASE)
            bad = None
            if pos_gap(back, x) > POS_TOL or rot_gap(back, x) > ROT_TOL:
                bad = "도달할 수 없음"
            elif any(abs(v) > lim for v, lim in zip(s, pour_move.JOINT_LIMIT)):
                j = next(k for k, (v, lim) in enumerate(zip(s, pour_move.JOINT_LIMIT)) if abs(v) > lim)
                bad = f"J{j + 1} {s[j]:.1f}° 가 한계를 넘음"
            elif abs(s[4]) < pour_move.WRIST_MIN:
                bad = f"손목 특이점 근처 (J5 {s[4]:.1f}°)"
            elif max(abs(a - b) for a, b in zip(s, guess)) > pour_move.STEP_JUMP:
                bad = "팔 모양이 바뀜"
            if bad:
                return ok, f"{c0 + (c - c0) * i / n:.0f}°: {bad}"
            q = s
        ok, p0, c0 = c, p1, c
    return ok, ""


def records():
    """지금까지의 붓기 기록 (RECORDS 파일들). 숫자로 못 읽는 칸은 None"""
    out = []
    for name in RECORDS:
        try:
            with open(os.path.join(pour_move.LOG_DIR, name), encoding="utf-8-sig", newline="") as fp:
                for row in csv.DictReader(fp):
                    d = {"run": row.get("실행ID")}
                    for key, col in (("n", "단계"), ("deg", "실제 각도(deg)"), ("j4", "J4 변화(mNm)"), ("j5", "J5 변화(mNm)"), ("total", "저울 총(g)"), ("cup0", "컵 처음(g)")):
                        try:
                            d[key] = float(row[col])
                        except (KeyError, TypeError, ValueError):
                            d[key] = None
                    d["ok"] = row.get("안전장치") != "예" and row.get("미끄러짐") != "예"
                    out.append(d)
        except FileNotFoundError:
            pass
    return out


def fit_scale(rows=None):
    """관절 값 -> 저울 값 환산을 지금까지 모인 짝으로 맞춤 -> ((J4 배율, J5 배율, 상수), 평균 오차 g, 짝 수). 저울 = 관절이 되게 하는 것이 목표 (12-16 사용자)
    J2 는 뺌: 11:36 에 36 g 을 80 g 때만큼 크게 읽음. 한 실행씩 빼고 맞춰 본 오차 (8 번 실행): J2 만 21 g, J2+J4 4.9 g, J4+J5 3.9 g"""
    pairs = [((J45[0], J45[1], 1.0), J45[2])]
    for d in records() if rows is None else rows:
        if d["j4"] is not None and d["j5"] is not None and d["total"] is not None:
            v, y = (d["j4"], d["j5"], 1.0), d["total"] - EMPTY_G
            if y >= 20.0 and abs(float(np.dot(v, SCALE)) - y) <= 30.0:   # 잘못 넣은 저울 값이나 크게 틀린 측정은 뺌
                pairs.append((v, y))
    if len(pairs) >= 8:
        x, y = np.array([v for v, _ in pairs]), np.array([v for _, v in pairs])
        k = np.linalg.lstsq(x, y, rcond=None)[0]
        if k[0] > 0.0 and k[1] >= 0.0:
            return tuple(float(v) for v in k), float(np.sqrt(np.mean((x @ k - y) ** 2))), len(pairs)
    return SCALE, 10.0, len(pairs)


def learn(rows=None):
    """기록(컵에 있던 양, 각도, 저울로 잰 나온 양)으로 각도 식을 고침 -> {"first", "next", "n1", "n2"} (12-16 사용자)
    첫 붓기:   나온 양 = a + b x (각도 - 90) + c x (컵 자갈 - CUP_STD)
    그다음:    나온 양 = A (두 번째만) + r x 지난번 나온 양 (세 번째부터) + s x (각도 - 지난 각도)
    기록이 적을 때는 손으로 맞춘 값(처음 값)에 가깝고, 쌓일수록 기록을 따라감"""
    def solve(mean, sd, lo, hi, data, noise):
        a, b = np.diag(1.0 / np.square(sd)), np.array(mean) / np.square(sd)
        used = 0
        for x, y in data:
            x = np.array(x)
            if abs(y - x @ np.array(mean)) > 60.0:              # 너무 다른 기록은 잘못 넣은 것으로 보고 뺌
                continue
            a, b, used = a + np.outer(x, x) / noise ** 2, b + x * y / noise ** 2, used + 1
        return [float(v) for v in np.clip(np.linalg.solve(a, b), lo, hi)], used

    first, after, runs = [], [], {}
    for d in records() if rows is None else rows:
        runs.setdefault(d["run"], {})[d["n"]] = d
    for run in runs.values():
        for n, d in run.items():
            if n is None or d["total"] is None or d["deg"] is None or not d["ok"]:
                continue
            out = d["total"] - EMPTY_G
            if n == 1:
                if d["cup0"] is not None and 5.0 < out < d["cup0"] - 5.0:
                    first.append(([1.0, d["deg"] - 90.0, d["cup0"] - CUP_STD], out))
                continue
            p, q = run.get(n - 1), run.get(n - 2)
            if not p or p["total"] is None or p["deg"] is None or (n > 2 and (not q or q["total"] is None)):
                continue
            g, last = max(0.0, d["total"] - p["total"]), 0.0 if n == 2 else max(0.0, p["total"] - q["total"])
            x = [1.0 if n == 2 else 0.0, last, d["deg"] - p["deg"]]
            if g > 0.0 or x[0] * AGAIN + x[1] + SLOPE * x[2] > 0.0:
                after.append((x, g))
    f, n1 = solve((G90, SLOPE, 1.0), (8.0, 2.0, 0.4), (-20.0, 6.0, 0.0), (60.0, 20.0, 1.5), first, 12.0)
    a, n2 = solve((AGAIN, 1.0, SLOPE), (8.0, 0.25, 2.5), (5.0, 0.3, 6.0), (50.0, 1.4, 20.0), after, 5.0)
    return {"first": f, "next": a, "n1": n1, "n2": n2}


def recommend(n, pick, gain, rem, cup=CUP_STD, model=None):
    """다음 각도. 많이 남았으면 크게, 목표에 가까울수록 조금씩 (12-16 사용자). cup = 처음 컵에 담은 자갈 (g), model = learn() 값
    처음은 목표보다 SHORT 만큼 모자라게. 그 뒤는 남은 양의 일부(part)만 나오게, 한 번에 cap° 까지만 올림"""
    m = model or {"first": (G90, SLOPE, 1.0), "next": (AGAIN, 1.0, SLOPE)}
    if n == 1:
        a, b, c = m["first"]
        return max(80.0, 90.0 + (rem - max(15.0, SHORT * rem) - a - c * (cup - CUP_STD)) / b)
    part, cap = next((p, c) for lo, p, c in STAGES if rem > lo)
    if gain < 2.0 and n > 2:
        cap *= 2.0                                              # 지난번에 안 나왔으면 조금 더 올려도 됨
    again, ratio, slope = m["next"]
    again = again if n == 2 else ratio * max(0.0, gain)
    return pick + max(-2.0, min(cap, (part * rem - again) / slope))


def predict(n, deg, pick, gain, left, cup, model):
    """이 각도로 부으면 이번에 나올 양 (g). 컵에 남은 양(left)보다 많을 수 없음"""
    if n == 1:
        a, b, c = model["first"]
        g = a + b * (deg - 90.0) + c * (cup - CUP_STD)
    else:
        again, ratio, slope = model["next"]
        g = (again if n == 2 else ratio * max(0.0, gain)) + slope * (deg - pick)
    return max(0.0, min(left, g))


def new_state(**kw):
    return {"est": 0.0, "n": 0, "deep": 0.0, "pick": FIRST, "gain": 0.0, "why": "", **kw}


@contextlib.contextmanager
def cup_coords(lift=None):
    """pour_move 의 잡는 좌표·붓는 좌표·힘을 이 안에서만 컵 값으로 바꿈 (cup_pour 와 통합 실행이 같이 씀). 끝나면 되돌림
    lift: 드는 높이도 바꿀 때 (통합 실행)"""
    names = ("B_X", "C_X", "A_DOWN", "POUR_X", "POUR_ABOVE", "GRIP_FORCE", "LIFT")
    keep = {n: getattr(pour_move, n) for n in names}
    pour = stand(YAW, GRIP_TO_LIP)
    try:
        pour_move.B_X = pour_move.at(keep["B_X"], 0, 0, -GRIP_DOWN)
        pour_move.C_X = pour_move.at(keep["C_X"], 0, 0, -GRIP_DOWN)
        pour_move.A_DOWN = GRIP_DOWN
        pour_move.POUR_X, pour_move.POUR_ABOVE = list(pour), list(pour)   # 위에 들르지 않고 든 자리에서 붓는 위치로 바로 감 (12-15 사용자)
        pour_move.GRIP_FORCE = GRIP_N
        if lift is not None:
            pour_move.LIFT = lift
        yield
    finally:
        for n, v in keep.items():
            setattr(pour_move, n, v)


def full_coords():
    """통합 실행(full_test)용. 잡는 곳이 40 mm 낮아진 만큼 더 들어서, 자리 위 높이(Z 344.7)는 병 때와 똑같이 함
    -> 앞뒤 동작(통 확인, 열기 다음, 닫기)이 지나는 길이 그대로"""
    return cup_coords(lift=pour_move.LIFT + GRIP_DOWN)


CUP_TOP = 300.0 + CUP_G          # 컵+자갈로 받아들이는 가장 큰 무게 (g, 컵 포함)


def start_weight(measured, goal, given=None):
    """컵+자갈 무게 (컵 포함 g) 를 정함. 사람이 준 값(given)이 있으면 그것, 없으면 든 직후 로봇이 잰 값(measured),
    그 값이 없거나 말이 안 되면(쏟을 양보다 10 g 넘게 안 들었거나 너무 무거움) 기본값. -> (무게, 어디서 왔나 글)"""
    if given is not None:
        return given, "입력값"
    low = max(40.0, goal + 10.0) + CUP_G
    if measured is not None and low <= measured <= CUP_TOP:
        return measured, "로봇이 든 직후 잰 값"
    why = "못 잼" if measured is None else f"잰 값 {measured:.0f} g 이 {low:.0f}~{CUP_TOP:.0f} g 밖"
    return CUP_STD + CUP_G, f"기본값 ({why})"


def run_full(node, auto, log, goals, cups=None, **move_kw):
    """통합 실행의 붓기: goals = {"A": 쏟을 자갈 g, "B": ...}, cups = {"A": 컵 무게 g (컵 포함), ...} 는 줄 때만 (안 주면 든 직후 로봇이 잰 값). 묻지 않고 관절 값으로만 판단.
    한 컵이라도 목표만큼 못 부으면 컵을 제자리에 놓은 뒤 오류를 내서 다음(뚜껑 닫기)으로 안 넘어감"""
    log.cups = {}
    cups = cups or {}

    def probe(**kw):
        name = log.cur["bottle"]
        done = {k: v for k, v in log.cups.items() if k != name}
        if any(not v["ok"] for v in done.values()):
            print("   앞 컵을 다 못 부어서 이 컵은 붓지 않고 제자리로", flush=True)
            return
        if name not in log.cups:
            w, src = start_weight(getattr(log, "robot_fixed", {}).get(name), goals[name], cups.get(name))
            print(f"   {name} 컵 무게(컵 포함) {w:.0f} g: {src}", flush=True)
            log.cups[name] = new_state(cup=w - CUP_G, site=name, ok=False, before=sum(v["est"] for v in done.values()))
        st = log.cups[name]
        print(f"   {name} 컵: 자갈 {goals[name]:g} g 쏟기 (받는 병 {EMPTY_G + st['before']:.0f} -> {EMPTY_G + st['before'] + goals[name]:.0f} g, 병 포함)", flush=True)
        make_probe(node, log, goals[name], st, GRIP_TO_LIP, alone=True)(**kw)
        st["ok"] = not st["why"] and st["est"] >= goals[name] - TOL

    with full_coords():
        pour_move.run(node, auto, log, bottles="".join(goals), tilt_probe=probe, lift_zero=True, lift_weigh=True, **move_kw)
    total = EMPTY_G + sum(v["est"] for v in log.cups.values())
    print("   컵 붓기 끝: " + ", ".join(f"{k} {v['est']:.0f}/{goals[k]:g} g ({v['n']} 번)" for k, v in log.cups.items())
          + f" | 관절로 잰 받는 병 약 {total:.0f} g (병 포함)", flush=True)
    bad = [f"{k}: {log.cups[k]['why'] or '목표에 못 미침'}" if k in log.cups else f"{k}: 안 부음" for k in goals if k not in log.cups or not log.cups[k]["ok"]]
    if bad:
        raise RuntimeError("컵 붓기를 다 못 함 (" + ", ".join(bad) + "). 컵은 제자리에 놓음")


def make_probe(node, log, goal, st, length, check=0, alone=False):
    """pour_move.run 의 붓기 단계 대신 부르는 함수를 만듦. st: 이어서 할 때 쓰는 값 (충돌 복구로 다시 불릴 수 있음)
    st["before"]: 이 컵을 붓기 전에 받는 병에 이미 들어간 자갈 (g, 통합 실행에서 두 번째 컵). st["site"]: 컵 자리
    alone: True 면 묻지 않고 관절 값으로만 끝까지 (통합 실행). 안전장치·미끄러짐·못 읽음이면 그 컵은 거기서 그만둠"""
    def probe(dr, line, force, pos, tilted, real, log):
        from DR_common2 import posx
        pos = list(pos)
        tare = EMPTY_G + st.get("before", 0.0)                   # 받는 병 + 먼저 부은 자갈
        rg = pour_move.Gripper() if real else None

        def fz():
            try:
                f = dr.get_tool_force(dr.DR_BASE)
                return float(f[2]) / G * 1000.0
            except Exception:
                return None

        def move(x, rot, lin, what, guard=False, soft=False):
            """직선 이동하고 도착 확인. guard 면 Fz 가 GUARD 넘게 늘 때 멈추고 True"""
            if dr.amovel(posx(x), vel=[lin, rot], acc=[lin, rot] if soft else [lin * 2, rot * 3], ref=dr.DR_BASE) != 0:
                raise RuntimeError(f"{what} 이동 명령 실패")
            t0, base, vals, done, cut = time.monotonic(), None, [], 0, False
            while dr.check_motion() == 0 and time.monotonic() - t0 < 2.0:
                time.sleep(0.02)
            t0 = time.monotonic()
            while done < 3:
                if dr.check_motion() == 0:
                    done += 1
                    time.sleep(0.05)
                    continue
                done = 0
                if guard and real and not cut:
                    v, now = fz(), time.monotonic() - t0
                    if v is not None and now >= 0.4:                # 출발 흔들림이 지난 뒤부터
                        vals.append((now, v))
                        new = [w for t, w in vals if t > now - 0.15]
                        old = [w for t, w in vals if now - GUARD_T - 0.15 < t <= now - GUARD_T]
                        first = [w for t, w in vals if t < 0.7]
                        if now >= 0.7 and len(new) >= 2:
                            v = sum(new) / len(new)
                            jump = v - sum(old) / len(old) if old else 0.0
                            base = sum(first) / len(first) if first else vals[0][1]
                            if jump >= GUARD or v - base >= GUARD_ALL:
                                cut = True
                                if not move_stop(node, 1):
                                    raise RuntimeError("움직이는 중 멈추기 실패")
                time.sleep(0.02)
            if dr.get_robot_state() != 1:
                raise RuntimeError(f"{what} 중 로봇이 멈춤: 펜던트 알람 확인")
            if not cut:
                now_x = dr.get_current_posx(dr.DR_BASE)[0]
                gp, gr = pos_gap(now_x, x), rot_gap(now_x, x)
                if guard and gp <= NEAR and gr <= NEAR and (gp > POS_TOL or gr > ROT_TOL):
                    print(f"   목표 조금 앞에서 멈춤 ({gp:.1f} mm, {gr:.1f}°) -> 그대로 진행", flush=True)
                elif gp > POS_TOL or gr > ROT_TOL:
                    line(x, [lin, rot])
            if vals:                                             # 힘이 어떻게 변했는지 남김 (안전장치 기준을 다시 볼 때 씀)
                step = max(1, len(vals) // 60)
                for t, w in vals[::step]:
                    append_csv("cup_force.csv", {"실행ID": log.id, "단계": st["n"], "이동": what, "시각(s)": r2(t), "Fz(g)": r2(w), "멈춤": "예" if cut else "아니오"})
            return cut

        def angle():
            return rot_gap(dr.get_current_posx(dr.DR_BASE)[0], pos)

        def back():
            """지금 기울기에서 세움. 60° 한 곳만 들름 (12-16 사용자: 90·77.8·60° 마다 멈칫거림. 바로 와도 계산상 간격 12~13 mm 로 같음).
            60° 는 무게 기준을 잴 때와 같은 길로 멈추려고 남김"""
            c = angle()
            for v in (SLOW_FROM, PRE):
                if c > v + 0.5:
                    slow = angle() > SLOW_FROM + 0.5
                    move(cup_pose(pos, v, length), SLOW_V if slow else RET_V, SLOW_LIN if slow else RET_LIN, f"{v:g}° 로 돌아오기", soft=True)
            now_x = dr.get_current_posx(dr.DR_BASE)[0]
            if pos_gap(now_x, pos) > POS_TOL or rot_gap(now_x, pos) > ROT_TOL:
                move(pos, MOVE_V, LIN_MOVE, "세우기")

        def torque():
            """세운 채 멈춰서 값이 안정될 때까지 기다린 뒤 관절 토크 6 개 (mNm)를 읽음. 움직이지 않음. 못 읽으면 None"""
            def read():
                try:
                    v = [1000.0 * float(x) for x in dr.get_joint_torque()[:6]]
                    return v if len(v) == 6 else None
                except Exception:
                    return None

            time.sleep(WAIT)
            t0, seen, calm = time.monotonic(), [], False
            while not calm and time.monotonic() - t0 < CALM_MAX:
                v, now = read(), time.monotonic()
                if v:
                    seen.append((now, v[3] * SCALE[0] + v[4] * SCALE[1]))
                new, old = [x for t, x in seen if t > now - 0.5], [x for t, x in seen if now - 1.0 < t <= now - 0.5]
                if now - t0 >= 1.0 and len(new) >= 3 and len(old) >= 3:
                    calm = abs(sum(new) / len(new) - sum(old) / len(old)) <= CALM
                time.sleep(0.05)
            waited = WAIT + time.monotonic() - t0
            print(f"   {'안정됨' if calm else '!! 다 안정되지 않았지만 그대로 잼'} ({waited:.1f} 초 기다림) -> {MEAS:g} 초 재는 중", flush=True)
            vals, end = [], time.monotonic() + MEAS
            while time.monotonic() < end:
                v = read()
                if v:
                    vals.append(v)
                time.sleep(0.05)
            return [trim_mean(list(v)) for v in zip(*vals)] if vals else None

        def slipped():
            w0 = log.grip.get(st.get("site", SITE))
            if not real or w0 is None:
                return False
            w = rg.width()
            print(f"   잡은 폭 {w:.1f} mm (잡을 때 {w0:.1f})", flush=True)
            return abs(w - w0) > SLIP

        back()
        top, bad = reach(dr, pos, length)
        if bad:
            print(f"   길 검사: {top:g}° 까지만 감 ({bad})", flush=True)
        else:
            print(f"   길 검사 통과: {top:g}° 까지", flush=True)
        if top < FIRST + 5.0:
            print("   !! 부을 수 있는 각도까지 못 가서 기울이지 않고 컵을 되돌려 놓음", flush=True)
            st["why"] = f"길 검사 실패: {bad}"
            return
        rows = records()
        coef, err, num = fit_scale(rows)
        print(f"   관절 -> 저울 환산: 짝 {num} 개로 맞춤, 평균 오차 ±{err:.0f} g", flush=True)
        if check:
            got = []
            for i in range(1, check + 1):
                move(cup_pose(pos, PRE, length), MOVE_V, LIN_MOVE, f"{PRE:g}° 들르기")
                move(pos, MOVE_V, LIN_MOVE, "세우기")
                t = torque()
                if t is None:
                    print(f"   {i}/{check} 못 읽음", flush=True)
                    continue
                got.append(t[3] * coef[0] + t[4] * coef[1])
                print(f"   {i}/{check} 첫 번째보다 {got[-1] - got[0]:+.1f} g", flush=True)
                append_csv("cup_check.csv", {"실행ID": log.id, "번호": i, **{f"J{k + 1}(mNm)": r2(t[k]) for k in range(6)}, "첫 번째보다(g)": r2(got[-1] - got[0])})
            if len(got) >= 3:
                m = sum(got) / len(got)
                sd = math.sqrt(sum((v - m) ** 2 for v in got) / (len(got) - 1))
                lim = 2.0 * math.sqrt(2.0) * sd                     # 나온 양은 두 번 잰 값의 차이라 흔들림이 1.4 배, 95 % 범위
                print(f"   흔들림: 가장 큰 차이 {max(got) - min(got):.1f} g, 표준편차 {sd:.1f} g -> 나온 양은 대략 ±{lim:.0f} g 까지 틀릴 수 있음 "
                      f"(목표 ±{GOAL_ERR:g} g: {'될 만함' if lim <= GOAL_ERR else '이대로는 모자람'})", flush=True)
            st["why"] = "무게 반복 재기 끝 (붓지 않음)"
            print("   컵을 제자리로", flush=True)
            return
        if st.get("t0") is None:
            # 부은 뒤와 똑같이 60° 에서 세우며 멈춘 상태로 기준을 잼 (관절 마찰 조건을 맞춤). 처음 한 번만. 12-16 09:52 안 들렀더니 -11 g 로 읽음
            print("   기준 무게 재기: 60° 까지 한 번 기울였다 세움 (처음 한 번만)", flush=True)
            move(cup_pose(pos, PRE, length), MOVE_V, LIN_MOVE, f"{PRE:g}° 들르기")
            move(pos, MOVE_V, LIN_MOVE, "세우기")
            st["t0"] = torque()
        model, cup = learn(rows), st.get("cup", CUP_STD)
        print(f"   각도 식: 첫 붓기 기록 {model['n1']} 개, 그다음 붓기 기록 {model['n2']} 개로 고침 | 컵 {cup + CUP_G:.0f} g (컵 포함)", flush=True)
        while st["est"] < goal - TOL:
            n = st["n"] + 1
            if alone and n > ALONE_MAX:
                st["why"] = f"{ALONE_MAX} 번 부어도 목표에 못 미침"
                break
            hi = min(top, max(FIRST_MAX, st["deep"] + STEP_MAX))
            rec = max(PRE + 1, min(hi, recommend(n, st["pick"], st["gain"], goal - st["est"], cup, model)))
            c = round(rec, 1)                                   # 각도는 묻지 않고 알아서 (12-16 사용자)
            guess = predict(n, c, st["pick"], st["gain"], max(0.0, cup - st["est"]), cup, model)
            print(f"   [{n}번째 붓기] 받는 병 {st['est'] + tare:.0f} -> 목표 {goal + tare:.0f} g (병 포함), 컵 {max(0.0, cup - st['est']) + CUP_G:.0f} g (컵 포함) -> {c:g}° 로 기울임, 부은 뒤 예상 {st['est'] + guess + tare:.0f} g" + (f" (지난번 {st['pick']:.1f}° 에서 {st['gain']:+.0f} g)" if n > 1 else "")
                  + ("" if alone else f". {GO:g} 초 뒤 움직임, 손 떼기 (Ctrl+C = 멈춤)"), flush=True)
            time.sleep(0.0 if alone else GO)
            st["n"] = n
            cut, steps = False, way(pos, c, length)
            for i, (v, x) in enumerate(steps):
                first = i == 0
                rot, lin = (MOVE_V, LIN_MOVE) if first else (SLOW_V, SLOW_LIN) if v > SLOW_FROM + 0.5 else (TILT_V, LIN_V)
                cut = move(x, rot, lin, f"{v:g}° 로 기울이기", guard=not first)
                if cut:
                    print(f"   안전장치: {angle():.0f}° 에서 힘이 갑자기 바뀜 -> 돌아옴. 컵이 받는 통에 닿았거나 한꺼번에 나온 것. 닿았으면 q 로 끝내고 up= 을 올릴 것", flush=True)
                    break
            a = angle()
            slip = slipped()
            back()
            t = torque()
            robot = None if t is None or st["t0"] is None else (t[3] - st["t0"][3]) * coef[0] + (t[4] - st["t0"][4]) * coef[1] + coef[2]
            print(f"   {n}번 {a:.1f}° | 로봇이 잰 받는 병 무게 (병 포함): " + ("못 읽음" if robot is None else f"약 {robot + tare:.0f} g (±{err:.0f})"), flush=True)
            sc, s = None, "r"
            if alone and not real:
                robot = st["est"] + guess                           # 가상 로봇은 힘 값이 없어서 예상대로 나온 것으로 봄
            if alone and (cut or robot is None or robot < -5.0):
                s, st["why"] = "q", "안전장치가 멈춤" if cut else "관절 값을 쓸 수 없음"
            while not slip and not alone:
                s = input("      받는 병을 재고 제자리에 놓은 뒤, 병까지 잰 값 넣고 Enter -> 바로 다음 붓기 (r = 관절 값으로, q = 끝): ").strip().lower()
                if s == "r" and (robot is None or robot < -5.0):
                    print("   관절 값을 쓸 수 없음 (못 읽었거나 마이너스). 무게를 넣거나 q", flush=True)
                    continue
                if s in ("r", "q"):
                    break
                if s == "":
                    print(f"   무게를 넣어야 다음으로 감 (안 나왔으면 빈 병 무게 {tare:g})", flush=True)
                    continue
                kind = s[0] if s[0] in "bg" else ""
                try:
                    v = float(s[len(kind):])
                except ValueError:
                    print("   숫자, r, q 중 하나로", flush=True)
                    continue
                if not 0.0 <= v <= 400.0:
                    print("   0~400 사이로", flush=True)
                    continue
                last = st.get("sc", tare) - tare              # 지난번 저울 자갈. 빠진 자갈은 줄지 않음
                fit = [v - tare] if max(-5.0, last - 10.0) <= v - tare <= 300.0 and (robot is None or abs(v - tare - robot) <= 45.0) else []
                if kind:
                    fit = [v if kind == "g" else v - tare]
                    if not -5.0 <= fit[0] <= 300.0:
                        fit = []
                if not fit:                                     # 병을 안 더한 값이나 잘못 친 값으로 기울이지 않게 다시 물음
                    print(f"   병까지 잰 값이 {v:g} g 이면 자갈 {v - tare:.0f} g 인데 관절 값·지난번 무게와 너무 다름. "
                          f"맞으면 b{v:g}, 자갈만 잰 값이면 g{v:g} 로 넣기", flush=True)
                    continue
                sc = max(0.0, fit[0]) + tare
                print(f"   병 포함 {sc:.0f} g 으로 기록 (자갈 {sc - tare:.0f} g, {'자갈만 잰 값' if kind == 'g' else f'병 {tare:g} g 뺌'})", flush=True)
                break
            now = sc - tare if sc is not None else None if robot is None else max(st["est"], robot)   # 지금까지 나온 양: 저울 값이 있으면 저울, 없으면 로봇
            gain = None if now is None else now - st["est"]
            row = {"실행ID": log.id, "단계": n, "목표(g)": goal, "컵 처음(g)": r2(cup), "붓기 전 컵(g)": r2(cup - st["est"]), "추천(deg)": r2(rec), "예상 양(g)": r2(guess), "고른 각도(deg)": r2(c),
                                        "실제 각도(deg)": r2(a), "안전장치": "예" if cut else "아니오", "미끄러짐": "예" if slip else "아니오",
                                        "로봇 누적(g)": r2(robot), **{f"J{k + 1} 변화(mNm)": None if robot is None else r2(t[k] - st["t0"][k]) for k in range(6)}, "저울 총(g)": r2(None if sc is None else sc - st.get("before", 0.0)), "이번에 나온 양(g)": r2(gain), "판단": "저울" if sc is not None else "로봇", "잡는 힘(N)": GRIP_N,
                                        "up": LIP_UP, "back": LIP_BACK}
            if real or not alone:                                   # 가상 로봇의 통합 실행은 기록에 섞지 않음
                append_csv("cup_pour6.csv", row)
            st["last"] = (row, robot) if sc is None and robot is not None else None   # 관절 값으로만 끝나면 마지막에 저울로 확인
            if sc is not None:
                print(f"   예상 (병 포함): {st['est'] + guess + tare:.0f} g | 실제 {sc:.0f} g | 차이 {gain - guess:+.0f} g, 남은 컵 무게 (컵 포함) {max(0.0, cup - now) + CUP_G:.0f} g", flush=True)
            st.update(pick=c, gain=gain or 0.0, deep=max(st["deep"], a))
            if now is not None:
                st["est"] = now
            if sc is not None:
                st["sc"] = sc
                if robot is not None:
                    print(f"   비교 (병 포함): 저울 {sc:.0f} g | 관절 {robot + tare:.0f} g | 차이 {robot - now:+.0f} g ({'목표 안' if abs(robot - now) <= GOAL_ERR else '목표 벗어남'}, 목표 ±{GOAL_ERR:g} g)", flush=True)
            if slip:
                st["why"] = "잡은 폭이 바뀜 (컵이 움직인 것으로 보임)"
                break
            if sc is None and s == "q":
                st["why"] = st["why"] if alone else f"사용자가 {n} 번째 뒤 끝냄"
                break
        print(f"   붓기 끝: {st['why'] or ('목표 도달' if st['est'] <= goal + GOAL_ERR else f"목표보다 {st['est'] - goal:.0f} g 넘음")} (받는 병 약 {st['est'] + tare:.0f} g (병 포함)). 컵을 제자리로", flush=True)

    return probe


def check_start(node):
    """움직이기 전 검사. 12-15 21:40: 놓기 전에 그리퍼가 잠겨 컵을 문 채 B 자리에 남은 로봇이
    다음 실행 첫 동작(시작좌표로 관절 이동)에서 충돌(알람 7060) -> 그런 상태면 움직이지 않고 멈춤"""
    import DSR_ROBOT2 as dr
    for c in (dr._ros2_get_current_posj, dr._ros2_get_robot_system):
        while not c.wait_for_service(timeout_sec=2.0):
            print(f"기다리는 중: {c.srv_name} (로봇 브링업이 켜져 있는지 확인)", flush=True)
    if dr.get_robot_system() == 0:                              # 실제 로봇
        pour_move.Gripper().status()                            # 잠겼으면 여기서 오류
    q = [float(v) for v in dr.get_current_posj()]
    if any(max(abs(a - b) for a, b in zip(q, j)) < 12.0 for j in (GRAB_J, GRAB_C_J, pour_move.A_J)):
        raise RuntimeError("로봇이 A, B, C 자리에 내려가 있음 (이대로 시작하면 부딪힘). 그리퍼를 벌리고 펜던트로 똑바로 위로 240 mm 올린 뒤 다시 실행")


def check_scale(st):
    """관절 값(r)으로만 부었으면 다 끝난 뒤 저울 값을 한 번 받아 비교하고 기록 (다음 실행부터 환산에 쓰임). 로봇은 안 움직임"""
    if not st.get("last"):
        return
    row, robot = st["last"]
    while True:
        s = input("받는 병을 재서 넣기 (병 포함, 그냥 Enter = 안 재고 끝): ").strip()
        if not s:
            return
        try:
            v = float(s)
        except ValueError:
            print("   숫자로", flush=True)
            continue
        if abs(v - EMPTY_G - robot) <= 60.0:
            break
        print(f"   관절 값 {robot + EMPTY_G:.0f} g 과 너무 다름. 병까지 잰 값인지 보고 다시", flush=True)
    diff = robot + EMPTY_G - v
    row = {**row, "저울 총(g)": r2(v), "판단": "끝나고 저울"}
    append_csv("cup_pour6.csv", row)
    print(f"마지막 비교 (병 포함): 저울 {v:.0f} g | 관절 {robot + EMPTY_G:.0f} g | 차이 {diff:+.0f} g ({'목표 안' if abs(diff) <= GOAL_ERR else '목표 벗어남'}, 목표 ±{GOAL_ERR:g} g)", flush=True)


def main():
    opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    usage = "쓰는 법: cup_pour [target=180] [up=42] [back=0] [stand=235] [check=10] [site=a]  (target = 다 부은 뒤 받는 병 무게 g, 병 80 g 포함, 90~230. site = 컵을 꽂은 자리 a, b, c, 기본 b)"
    if any("=" not in a for a in sys.argv[1:]) or set(opts) - {"target", "up", "back", "stand", "check", "site"}:
        sys.exit(usage)
    try:
        target = float(opts.get("target", 100 + EMPTY_G)) - EMPTY_G   # 넣는 값은 병 포함, 안에서는 자갈만 (12-16 사용자)
        back = float(opts.get("back", LIP_BACK))
        check = int(opts.get("check", 0))
        up = float(opts.get("up", LIP_UP))
        stand_z = float(opts.get("stand", STAND_Z))
    except ValueError:
        sys.exit(usage)
    if not 10 <= target <= 150 or ("check" in opts and not 3 <= check <= 30) or not -20 <= up <= 60 or not -20 <= back <= 60 or not 205 <= stand_z <= 300:
        sys.exit(usage)

    site = opts.get("site", SITE).upper()
    if site not in ("A", "B", "C"):
        sys.exit(usage)
    globals()["SITE"] = site                    # 컵을 꽂은 자리 (12-16 사용자: A 자리로도)
    globals()["STAND_Z"] = stand_z
    globals()["LIP_BACK"] = back
    globals()["LIP_UP"] = up                    # cup_pose 가 읽음

    from labper.run_log import Log
    old = os.environ.get("LABPER_RECORD")      # 실행 신호는 아래 RunSignal 하나만 냄 (pour_test 와 같은 방식)
    os.environ["LABPER_RECORD"] = "0"
    run_log = Log("cup_pour")
    if old is None:
        del os.environ["LABPER_RECORD"]
    else:
        os.environ["LABPER_RECORD"] = old

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("cup_pour", namespace=ROBOT_ID)
    DR_init.__dsr__node = node
    sig = run_signal.RunSignal("cup_pour").start()
    log = RunLog(True, prefix="cup_")
    st = new_state(site=SITE)
    result, code = "오류", 1
    print(f"컵 붓기: {SITE} 자리 컵, 잡는 높이 Z {pour_move.B_X[2] - GRIP_DOWN:.1f}, {GRIP_N:g} N | 목표 받는 병 {target + EMPTY_G:g} g (병 포함, 자갈 {target:g} g) | "
          f"입구 높이 병 때보다 {up:+g} mm, 가운데보다 {back:g} mm 뒤", flush=True)
    try:
        while not check:
            s = input(f"자갈을 담은 컵 무게 (컵까지, 빈 컵 {CUP_G:g} g) 넣고 Enter. 그냥 Enter = {CUP_STD + CUP_G:g}: ").strip()
            try:
                cup = float(s) - CUP_G if s else CUP_STD
            except ValueError:
                print("   숫자로", flush=True)
                continue
            if not 40.0 <= cup <= 300.0:
                print(f"   컵 포함 {40 + CUP_G:.0f}~{300 + CUP_G:.0f} g 사이여야 함", flush=True)
            elif cup < target + 10.0:
                print(f"   컵 포함 {cup + CUP_G:.0f} g 으로는 모자람. 컵 포함 {target + 10.0 + CUP_G:.0f} g 넘게 담아 주세요", flush=True)
            else:
                st["cup"] = cup
                print(f"   컵 포함 {cup + CUP_G:.0f} g (자갈 {cup:.0f} g)", flush=True)
                break
        if site == "A":
            print("   !! A 자리에서 옮길 때 B 자리 위를 낮게 지나감: B 자리에 병이 없는지 확인", flush=True)
        input("로봇이 움직입니다. 비상정지에 손을 두고 Enter (취소 Ctrl+C): ")
        check_start(node)
        with cup_coords():
            pour_move.run(node, True, log, bottles=SITE, tilt_probe=make_probe(node, log, target, st, GRIP_TO_LIP, check), lift_zero=True, lift_weigh=False)
        result, code = "완료", 0
        check_scale(st)
    except (KeyboardInterrupt, EOFError):
        print("\n중단", flush=True)
        result = "중단"
        stop_robot(node)
    except Exception as e:
        print(f"\n오류로 멈춤: {e}", flush=True)
        run_log.error(e)
        stop_robot(node)
    finally:
        log.end(result)
        sig.stop(result)
        print(f"결과: {result} | 붓기 {st['n']} 번, 받는 병 약 {st['est'] + EMPTY_G:.0f} g (병 포함) | 기록 {pour_move.LOG_DIR}/cup_pour6.csv", flush=True)
        run_log.close(result)
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
