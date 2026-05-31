# CRANE RL Training Status

> 자동 업데이트 파일 — 루프가 깨어날 때마다 갱신됩니다.  
> 마지막 업데이트: **2026-05-31 21:08 KST** (iter 2145)

---

## 현재 실험

| 항목 | 값 |
| ---- | -- |
| **Task** | Push (`Isaac-CRANE-SpotArm-Push-v0`) |
| **Algorithm** | PPO v9 (RSL-RL, fixed LR) |
| **Log** | `logs/push_train_v9.log` |
| **Container** | `crane_run32` (Up) |
| **상태** | 🟡 학습 중 — 로코모션 학습됨, 태스크 미진행 |
| **시작** | 2026-05-31 20:33 KST |
| **현재 iter** | 2145 / 20000 |
| **마지막 체크** | 2026-05-31 21:08 KST |
| **다음 체크** | 2026-05-31 21:38 KST |

---

## v9 Config

| 파라미터 | 값 | 변경 이유 |
| -------- | -- | --------- |
| `schedule` | `fixed` | adaptive가 peak에서 LR 올려 catastrophic update 유발 |
| `learning_rate` | `3e-4` | 1e-3보다 보수적, 안정적 수렴 |
| `init_std` | `1.0` | v1-v4 실패 원인 수정 |
| `obs_normalization` | `False` | 붕괴 후 obs 폭발 방지 |
| `alive` weight | `2.0` | (5.0→2.0) 서있는 것이 지나치게 매력적인 것 방지 |
| `clip_param` | `0.2` | — |
| `max_grad_norm` | `1.0` | — |

---

## 최신 지표 (iter 2145)

```
ep_len_mean   : 349  (최근 20iter 평균, 범위 133–407)
reward_mean   : 12.0 (최근 20iter 평균)
action_std    : 0.12 (⚠️ 낮음 — 엔트로피 감소 중)
robot_fall    : ~47% (에피소드 절반은 낙상으로 종료)
box_at_target : ≈0.0001 (⚠️ 태스크 진행 없음)
```

---

## 전체 학습 궤적

| iter     | ep_len  | reward  | 비고                         |
| -------- | ------- | ------- | ---------------------------- |
| 0        | 1.3     | -0.01   | 시작                         |
| 100      | 14      | 0.28    | 느린 시작                    |
| 200      | **499** | 10.8    | 로코모션 학습 돌파구         |
| 300      | 573     | 20.9    | 성장 중                      |
| 500      | 493     | 21.0    | 안정적                       |
| 1000     | 441     | 20.7    | 유지                         |
| **1400** | **649** | 30.0    | 역대 최고 (Push 기준)       |
| 1500     | 215     | 10.1    | 67% 하락 (100iter 내)        |
| 2000     | 483     | 22.3    | 회복                         |
| **2145** | **349** | **12.0** | 현재 — 하락 추세            |

**핵심 관찰**: fixed LR 덕분에 1500iter에서 67% 급락 후에도 영구 붕괴 없이 회복. 하지만 peak(649) 이후 ep_len 평균이 점차 하락 중.

---

## 판단 및 다음 액션

| 조건 | 임계값 | 현재 상태 |
| ---- | ------ | --------- |
| ep_len 급락 (100iter 내 >50%) | 위험 | iter 1500 발생, 회복됨 ✅ |
| ep_len < 100 (200iter 유지) | 재시작 | 아직 해당 없음 |
| box_at_target > 0.01 | 태스크 학습 | ❌ 아직 0 |
| ep_len > 800 (500iter 유지) | 성공, CoopPush 전환 | ❌ 아직 미달 |

**현재 판단**: 계속 모니터링. ep_len이 100 이하로 200iter 이상 지속되면 태스크 보상 가중치 조정 후 v10으로 재시작.

---

## 실험 이력 요약

| Run | Algorithm | 최고 ep_len | 결과 | 실패 원인 |
| --- | --------- | ----------- | ---- | --------- |
| PPO v1–v4 | PPO | ~24 | ❌ 붕괴 | init_std=0.3, entropy collapse |
| PPO v5 | PPO | ~82 @ iter100 | ⚠️ 조기 종료 | TQC 시도 위해 수동 종료 |
| PPO v6 | PPO | 331 | ❌ adaptive LR 붕괴 | adaptive LR이 peak에서 상승 |
| PPO v7 | PPO | ~10 | ❌ stuck | alive < robot_behind_box 가중치 역전 |
| TQC v1–v3 | TQC | 1 | ❌ | learning_starts>0 → ±100 random action |
| TQC v4 | TQC | 1500 (standing) | ❌ | ent_coef→0 entropy collapse |
| TQC v5 | TQC | 1500 (standing) | ❌ | ent_coef=0.01 → action_smoothness 폭발 |
| **PPO v9** | **PPO** | **649** | 🟡 **진행 중** | fixed LR, 회복 패턴 확인 |

---

## 루프 액션 로그

| 시간 (KST) | iter | 이벤트 | 액션 |
| ---------- | ---- | ------ | ---- |
| 2026-05-31 20:33 | — | 학습 미실행, v9 log 없음 | push_train_v9.log로 학습 시작 |
| 2026-05-31 21:08 | 2145 | ep_len=349, 로코모션 학습됨, 태스크 미진행 | 모니터링 계속 — 개입 불필요 |
