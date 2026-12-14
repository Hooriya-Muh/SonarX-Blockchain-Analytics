# EvidenceChain — Agent System Design

## Overview
기획 → 구현 → 테스트 → 평가 사이클을 에포크 단위로 반복.
목표: 블록체인 전문가 점수 95/100 달성.

---

## 에이전트 목록

### 1. Planner Agent (매 에포크 새로 spawn)
**역할:** 평가 결과를 분석하여 다음 에포크 작업을 우선순위 순으로 3개 이하로 세분화.

**입력:**
- 현재 에포크 평가 보고서 (correct/partial/FP + top-3 fixes)
- EVAL_RUBRIC.md 히스토리
- AI Advisor 권고사항

**출력 형식 (EPOCH_LOG.md에 기록):**
```
## Epoch N — Plan
- Fix 1: [설명] | 예상 +X점 | 파일: [경로:라인]
- Fix 2: [설명] | 예상 +X점 | 파일: [경로:라인]
```
**규칙:** 계획만 수립. 코드 수정 금지.

---

### 2. Implementation Agent
**역할:** Planner 태스크를 코드로 구현.

**입력:** Epoch N Plan + 수정 대상 파일
**출력:** 코드 변경 + 변경 요약 (EPOCH_LOG.md 기록)
**규칙:**
- 기존 코드 Read 후 수정
- 기존 correct 메커니즘 제거되지 않도록 주의

---

### 3. Test Agent (Bash 직접 실행 — agent 불필요)
**역할:** 파이프라인 실행 및 결과 수집.

---

### 4. Blockchain Expert Evaluator Agent  ★ PERSISTENT
**역할:** 메커니즘 채점 + 다음 에포크 개선 방향 제시.

---

### 5. AI Advisor Agent
**역할:** 블록체인 전문가 평가 기반으로 구체적 코드 수준 개선안 제시.

**입력:** 평가 보고서 + 수정 대상 파일 핵심 로직
**출력:**
- 파일별 변경 방안 (라인 번호 포함)
- 예상 점수 상승
- 난이도 (trivial / low / medium / high)

---

## Cycle Flow

```
[Planner] ──plan──▶ [Implementation] ──code──▶ [Test: Bash]
    ▲                                                 │
    │                                              results
    │                                                 │
[AI Advisor] ◀──fixes── [Blockchain Expert ★] ◀──────┘
    │                   (SendMessage 재사용)
    └──────────────── EPOCH N+1 ──────────────────▶
```

---

## Agent Spawn 규칙

| 에이전트          | 방식              | 비고                       |
|-----------------|-------------------|---------------------------|
| Planner         | 새로 spawn        | stateless OK               |
| Implementation  | 새로 spawn        | stateless OK               |
| Test            | Bash 직접 실행    | agent 불필요               |
| **Blockchain Expert** | **SendMessage 재사용** | agentId 만료 시만 새로 spawn |
| AI Advisor      | 새로 spawn        | stateless OK               |

---
