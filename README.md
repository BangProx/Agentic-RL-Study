# Agentic-RL-Study

Agentic RL 연구를 위한 작은 웹 환경과 실행·평가 코드입니다.

**진행 순서:** 웹 에이전트 환경·평가 → prompt-only baseline → SFT → GRPO 비교 실험을 먼저 합니다. 이후 GRPO/PPO를 직접 구현하며 RL 원리를 공부합니다. 전체 계획은 [ROADMAP.md](ROADMAP.md), 실행 기록은 [research_log.md](research_log.md)에 있습니다.

## 현재 구현

- SQLite + FastAPI `tracker` 앱: 검색, 상태·담당자·라벨 수정.
- Chromium/Playwright 에이전트 환경: 텍스트 accessibility tree와 element ID를 관측하고 JSON 행동을 실행.
- Task 3종: `change_status`, `change_assignee`, `triage_issue`.
- Strict grader: 요청한 변경을 모두 만족하고, 다른 필드나 레코드를 변경하지 않았을 때만 성공.
- 환경 reset/replay와 중간 snapshot/restore.
- JSONL 행동 기록과 task 단위 bootstrap 95% CI, template별 성공률·행동 수·invalid action 비율·토큰 사용량.
- 환경 검증용 scripted oracle와 로컬 vLLM 모델 연결.

SFT/RL 학습 코드는 다음 단계입니다. Scripted oracle는 정답 대상과 변경 값을 알고 실행하는 **환경 검증 도구**입니다. 이 결과로 모델 성능이나 RL 효과를 주장하지 않습니다.

첫 검증에서는 전체 테스트 32개와 oracle 24/24 episode가 통과했습니다. [평가 요약](reports/tracker-smoke.summary.json)을 참고하세요.

## 설치 및 첫 실행

Python 3.11 이상과 [uv](https://docs.astral.sh/uv/)를 사용합니다. 저장소 루트에서 실행하세요.

```bash
uv sync --locked
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/ms-playwright"
uv run playwright install chromium --only-shell
uv run webops-eval --policy scripted --split test \
  --count-per-template 4 --samples 2 --output outputs/scripted-test.jsonl
uv run pytest -q
```

Task 12개를 두 번씩 실행합니다. 출력은 trajectory JSONL과 같은 이름의 `.summary.json`입니다. 기존 파일은 덮어쓰지 않으므로 재실행할 때 새 출력 경로를 지정하세요. 실행 중 인프라 오류가 나면 실패한 평가를 성공률에 섞지 않고 예외로 중단하며, 이미 수집된 JSONL은 남습니다.

## 실제 모델 baseline

GPU와 모델에 맞는 환경에서 vLLM 서버를 별도로 실행한 뒤 연결합니다. 모델명은 서버의 served model name을 사용하세요. vLLM/PyTorch 학습 스택은 CPU 환경·평가용 의존성과 별도로 관리합니다.

```bash
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/ms-playwright"
uv run webops-eval --policy vllm \
  --base-url http://127.0.0.1:8000/v1 --model YOUR_SERVED_MODEL \
  --split val --count-per-template 4 --samples 4 \
  --temperature 0.7 --seed 0 --output outputs/model-val.jsonl
```

모델에는 task 지시문, 공개된 브라우저 관측, 이전 행동·결과만 전달합니다. 내부 DB, 정답 대상 ID, grader의 기대 값은 전달하지 않습니다. 응답은 아래 형태의 JSON 객체 하나입니다. Markdown이나 잘못된 JSON도 원문을 기록하고 invalid action으로 처리합니다.

```json
{"type":"click","id":"issue-2"}
{"type":"type","id":"search","value":"login"}
{"type":"select","id":"status","value":"closed"}
{"type":"done"}
```

모든 행동은 step 예산을 사용합니다. `done`은 `terminated`, 최대 step 또는 연속 invalid action 한도는 `truncated`입니다. 중간 보상은 0이며 종료 시 최종 DB 상태에 대한 binary reward를 반환합니다. 모델 호출·브라우저 인프라 오류는 예외로 전파됩니다.

모델 평가 요청에는 episode별 decoding seed를 전달하고 trajectory에 기록합니다. seed는 `--seed + task_index × samples + sample_index`입니다. 환경 replay는 결정론 테스트로 검증하며, 모델 생성의 완전한 재현성은 서버·모델 버전과 실행 조건까지 확인해야 합니다. vLLM API의 지원 범위는 [공식 문서](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/)를 참고하세요.

## 평가 범위와 복원 범위

`train`, `val`, `test`는 고정한 서로 다른 seed 범위를 사용합니다. 현재 test는 **같은 task template의 새 인스턴스** 평가입니다. OOD template/app 평가는 아직 없습니다. 모델·prompt·학습 설정 선택은 val에서 하고, test는 최종 비교에 사용합니다.

같은 task의 반복 실행은 한 cluster로 묶어 bootstrap합니다. `pass@1`은 task별 평균 성공률의 평균입니다. 각 task를 동일하게 두 번 이상 실행하면 `pass^n`으로 n번 모두 성공한 task 비율도 기록합니다. 토큰 집계는 매 호출의 입력·출력 사용량 합이며, 반복해서 전달한 history도 입력 비용에 포함됩니다.

Snapshot은 DB, URL/query, browser storage, 저장 전 input/select 값, step·invalid 횟수, 마지막 결과와 종료 상태를 복원합니다. 현재 앱은 서버 렌더링 HTML이며 browser back/history, 동적 JavaScript 상태, 실행 중 요청의 복원은 범위 밖입니다. 각 episode의 브라우저 요청은 앱의 ASGI transport로 처리하므로 별도 웹 서버가 필요하지 않습니다.

## 다음 실험

1. 작은 오픈 모델의 val baseline을 측정하고 실패 trajectory를 읽습니다.
2. Train task에서 성공 데이터를 수집해 SFT하고, 같은 평가 조건으로 비교합니다.
3. 같은 SFT checkpoint에서 GRPO를 시작합니다. 같은 task·초기 상태의 rollout끼리 group을 구성하고 관측 토큰은 학습 loss에서 제외합니다.
4. SFT와 SFT+RL을 성공률·실패 유형·rollout/토큰/GPU 시간으로 비교합니다. 개선이 없어도 해석 가능한 결과를 남깁니다.
5. 이후 `rl_from_scratch/`에서 REINFORCE → GRPO → PPO를 작은 과제로 직접 구현하고 기존 trainer와 비교합니다.
