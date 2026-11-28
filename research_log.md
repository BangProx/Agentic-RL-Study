# Research log

## 2026-10-07 — 웹 환경·평가의 첫 구현

- 우선순위: 웹 에이전트 환경·평가 → prompt-only → SFT → GRPO 비교 실험. 이후 GRPO/PPO 직접 구현.
- 첫 연구 질문: 동일한 SFT 초기값에서 online RL이 새 task 인스턴스의 strict success를 높이는가?
- 이번 구현: tracker 한 앱, task 3종, terminal binary reward, 브라우저 rollout, strict DB grader, JSONL과 평가 요약.
- 검증 범위: scripted oracle 성공, grader의 부분 완료·잘못된 대상·부작용 거부, reset/replay와 저장 전 폼 snapshot 복원, 모델 prompt의 정답 정보 제외.
- 검증 결과: 전체 테스트 32개 통과. Test task 12개를 두 번씩 실행한 scripted oracle 24/24 성공, 평균 행동 수 4.33, invalid action 0. [평가 요약](reports/tracker-smoke.summary.json).
- 평가 한계: 현재 test는 같은 template의 새 seed 인스턴스다. Scripted oracle는 환경 검증용이며 학습 모델 baseline이 아니다. 모델 평가·SFT/RL 학습 결과는 아직 없다.
- 리소스 확인: 서버에서 RTX PRO 6000 96GB 5장과 RTX PRO 5000 48GB 1장을 확인했다. 가용 메모리는 시점에 따라 달라지며 이번 구현은 GPU를 할당하지 않았다.
- 다음: 모델 serving 환경과 사용할 GPU를 정하고 val baseline을 수집한다. 성공·실패가 혼재하는지 확인한 뒤 SFT 데이터를 수집한다.
