# 캠퍼스 건물 질의응답 — 평가 코드 (Team2)

가톨릭대학교 성심교정 건물 사진과 질문으로 답을 찾는 멀티모달 RAG 프로젝트의 **명세 평가 코드**입니다(`docs/명세서.txt`, 가이드 슬라이드 기준).
실제 동작하는 데모(Chroma·건물 식별·검색·답변 앱, DB 구축 스크립트)와 이전 보충 분석 코드는 이 저장소에 없고 별도로 보관합니다.

공식 평가(명세 ①②)는 Docker·Chroma·DINOv2 모델·원본 영상 없이 `data/`의 파일만으로 재현됩니다. 재정렬기 모델(bge-reranker-v2-m3)만 처음 실행할 때 내려받으며, 호출을 새로 만들 때는 GPU가 없으면 느립니다.
**DINOv2 영상 검색 + bge-reranker-v2-m3 LoRA 재정렬**(팀 보고서의 최종 구성)은 `eval/run_dinov2_bge_lora.py` 하나로 임베딩 → 학습 → 평가를 돌릴 수 있습니다(아래 "한 번에 실행하기"). 프레임 이미지(`data/frames/`)는 저장소에 있으므로 원본 영상은 필요 없습니다.
시험한 환경: Windows 11, Python 3.10, RTX 3060 Laptop(6GB). 새 가상환경에서 `requirements.txt`만 설치해 아래 "실행 방법"의 4개 명령이 되는 것을 확인했습니다. 임베딩 계산·LoRA 학습에는 `requirements-models.txt`(torch, CUDA GPU)가 필요합니다. Mac/Linux는 시험하지 못했습니다.

## 한 번에 실행하기: DINOv2 + bge LoRA
```
pip install -r requirements.txt -r requirements-models.txt   # GPU torch는 requirements-models.txt 첫머리 안내대로 먼저 설치
python eval/run_dinov2_bge_lora.py                           # ① DINOv2 임베딩 ② fold별 LoRA 학습 ③ 검색 평가(학습 전·후)
python eval/run_dinov2_bge_lora.py --with-qa                 # + ④ QA 평가(Claude 호출, ANTHROPIC_API_KEY 필요)
```
- ① `data/frame_embeddings_dinov2.npz`가 있으면 그대로 쓰고(저장소에 포함), 없거나 `--recompute-embeddings`면 `data/frames/`의 프레임 1364장에서 DINOv2-base(`facebook/dinov2-base`, 정사각 흰색 패딩, [CLS | 패치 평균] 1536차원)로 새로 계산합니다. 새로 계산한 값이 저장소의 npz와 같은 것을 확인했습니다(프레임별 코사인 유사도 최소 0.999998).
- ② `finetune_reranker_pair.py --lr 1e-4 --epochs 4`: `data/pair_splits.csv`의 6 fold마다 bge-reranker-v2-m3에 LoRA를 학습합니다(CUDA GPU 필수, 어댑터는 `~/reranker_adapters`, 환경변수 `RERANKER_ADAPTER_DIR`로 바꿈). 이미 학습한 어댑터로 평가만 하려면 `--skip-train`.
- ③ `evaluate_retrieval_qapair_reranker_kfold.py`를 학습 전(`ep0`)과 학습 후(`ep4`)에 대해 실행합니다(API 없음). 결과는 `results/retrieval_qapair_reranker_dinov2_bge-ft-lrpairq0.0001-ep{0,4}_top5_a0.5_qdesc_group_kfold.csv`입니다.
- 걸린 시간(RTX 3060 Laptop 기준): 학습은 1에폭 약 6~7분이라 6 fold × 4에폭에 약 2.5시간, 검색 평가는 어댑터 하나에 약 25분입니다(학습 전·후 두 번). 전체를 처음부터 돌리면 약 3.5시간입니다.
- `--lr`, `--epochs`로 다른 설정도 돌릴 수 있습니다. 보고서 값은 1e-4, 4에폭입니다.

## 실행 방법
```
pip install -r requirements.txt       # 결과 확인에 필요한 패키지 5개
python eval/evaluate_retrieval.py     # 명세 ① 건물 검색 → results/retrieval_dinov2.csv
python eval/evaluate_qa.py            # 명세 ② QA(예/아니오 + 주관식, 평가명세서 방식) → results/qa_summary_dinov2_claude-haiku-5-5_spec.csv
python eval/make_report.py            # 슬라이드 42 양식 표와 예/아니오 혼동행렬 그림, _spec 기록 기준 (API 호출 없음)
```
- `evaluate_retrieval.py`, `evaluate_qa.py`, `make_report.py`는 `--embeddings 이름`(기본 `dinov2`)을 받고, `evaluate_qa.py`와 `make_report.py`는 `--generator 이름`(기본 `claude-haiku-5-5`)도 받습니다. 결과 파일 이름에 이 두 이름이 붙어서 모델마다 결과가 따로 저장됩니다.
- `evaluate_qa.py`는 `results/qa_calls_<임베딩>_<생성기>.jsonl`에 이미 있는 호출을 건너뜁니다. 지금 저장소 상태에서 그대로 실행하면 API를 호출하지 않고(API 키·torch·anthropic 불필요) 저장된 기록으로 요약만 다시 계산하며, 몇 초 걸립니다. 처음부터 다시 호출하려면 `pip install -r requirements-models.txt`를 하고 이 파일을 지우세요(입력 약 57만·출력 약 7만 토큰, `ANTHROPIC_API_KEY` 필요).
- `evaluate_retrieval.py`는 API가 필요 없습니다.
- 분할은 `python eval/make_splits.py`로 다시 만들 수 있고 결과(`data/splits.csv`)는 같습니다.
- 스크립트 첫머리에서 pandas를 torch보다 먼저 불러오는 것은 의도입니다. Windows에서 순서가 바뀌면 프로세스가 비정상 종료되는 문제가 있었습니다.

## 다른 모델로 시험하기
같은 분할·지표·프롬프트로 부품만 바꿔 비교할 수 있게 두 곳을 열어 두었습니다. 결과를 낼 때는 **어느 부품이 바뀌었는지** 함께 적어 주세요.

**① 다른 이미지 인코더** (`eval/image_embedding.py`)
1. `image_embedding.py`의 `DINOv2`·`EVACLIP`처럼 `transform(이미지 경로 목록) -> (N, D) 단위벡터` 메서드를 가진 클래스를 만들고, `make_frame_embeddings.py`의 `ENCODERS`에 `--model` 이름으로 등록합니다. 행마다 길이가 1이어야 합니다(평가가 내적을 코사인 유사도로 쓰며, 아니면 불러올 때 오류가 납니다).
2. 영상 파일을 `data/` 아래(하위 폴더 가능)에 둡니다. `make_frame_embeddings.py`가 영상에서 프레임을 영상 길이에 따라 10~20장(1초에 한 장 기준, 각 구간의 가운데) `data/frames/`에 뽑고 `data/frames.csv`를 만듭니다(둘 다 이미 있으면 다시 뽑지 않음). `pip install opencv-python`이 필요합니다.
3. `python eval/make_frame_embeddings.py --model 모델이름 --name 이름` → `data/frame_embeddings_이름.npz`
4. `python eval/evaluate_retrieval.py --embeddings 이름`, `python eval/evaluate_qa.py --embeddings 이름`
   새 임베딩 이름으로 `evaluate_qa.py`를 처음 돌리면 저장된 기록이 없어서 호출이 **새로 약 656건** 생깁니다(기본 생성기 Claude 기준 입력 약 57만 토큰, API 비용 발생). Oracle 호출은 임베딩과 무관하지만 기록이 이름별로 따로 저장되므로 다시 호출합니다.

**② 다른 답변 생성기** (`eval/generators.py`)
1. `generate(system_prompt, user_prompt)`를 가진 클래스를 만들고 `make_generator`에 이름을 추가합니다(파일 맨 위 설명 참고). 로컬 모델은 `max_workers = 1`.
2. `python eval/evaluate_qa.py --generator 이름`

**아직 열려 있지 않은 것**: 사진을 입력으로 받는 재정렬기(지금은 질문과 설명만 받음). 재정렬기 LoRA 학습 코드는 `eval/finetune_reranker*.py`에 있습니다. 학습한 모델은 seed마다 train 영상으로만 따로 학습하고 val로만 설정을 골라야 합니다(test 영상은 어떤 seed의 학습에도 쓰지 않음).

## 코드 읽는 순서
1. `eval/data_loading.py` — 파일 읽기 함수, 결과 파일 이름 규칙(`result_path`), `building_max_scores`(건물마다 가장 비슷한 프레임의 유사도). 모든 스크립트가 공통으로 씁니다.
2. `eval/evaluate_retrieval.py` — `evaluate_seed`가 seed 하나의 점수를 계산하고, `main`이 seed 평균·표준편차를 냅니다.
3. `eval/evaluate_qa.py` — 위에서 아래로 읽으면 됩니다.
   `build_prompt`(프롬프트) → `building_probabilities`(사진 → 건물 확률) → `pick_description`(후보 중 설명 1개 선택) → `build_jobs`(oracle·echo 호출 목록) → `call_model`(생성기 한 건) → `run_calls`(병렬 호출과 기록 저장) → `summarize`(정확도·혼동행렬) → `main`.
4. `eval/make_report.py` — 결과 파일을 표와 그림으로 정리합니다.
5. DINOv2 + bge LoRA 파이프라인: `eval/run_dinov2_bge_lora.py` → `finetune_reranker_pair.py`(학습) → `reranker.py`(어댑터 불러오기) → `evaluate_retrieval_qapair_reranker_kfold.py`(평가).
6. 새 모델을 붙일 때: `eval/image_embedding.py`, `eval/make_frame_embeddings.py`, `eval/generators.py`.

## 폴더 구성
| 위치 | 내용 |
|---|---|
| `eval/data_loading.py` | `data/`를 읽는 공통 함수, 결과 파일 이름 규칙, 건물별 최대 유사도 계산 |
| `eval/image_embedding.py` | 이미지 인코더(`DINOv2` = 평가 기본 임베딩, `EVACLIP`). 새 인코더는 같은 형태의 클래스로 추가 |
| `eval/make_frame_embeddings.py` | 영상 → 프레임 이미지·`data/frames.csv` → `data/frame_embeddings_<이름>.npz` (`--model dinov2` 또는 `evaclip`) |
| `eval/run_dinov2_bge_lora.py` | DINOv2 임베딩 → fold별 bge LoRA 학습 → 검색 평가를 한 번에 실행 |
| `eval/finetune_reranker_pair.py` | 영상 쌍 6-fold 재정렬기 LoRA 학습 (`data/pair_splits.csv`) |
| `eval/evaluate_retrieval_qapair_reranker_kfold.py`, `eval/evaluate_qa_pair_kfold.py` | 6-fold 검색·QA 평가 (재정렬기 이름으로 학습 전·후 비교) |
| `eval/generators.py` | 답변 생성기(Claude). 새 생성기를 `make_generator`에 추가 |
| `eval/reranker.py` | bge-reranker-v2-m3로 질문–설명 관련도를 계산하는 `rerank_scores`와 0~1 정규화 `minmax` |
| `eval/make_splits.py` | 영상 129개를 건물 비율을 유지해 train/val/test로 나눔(seed 0~3) |
| `eval/evaluate_retrieval.py` | 명세 ① 건물 검색 평가 |
| `eval/evaluate_qa.py` | 명세 ② QA 평가(EchoSight·Oracle 조건) |
| `eval/make_report.py` | 결과 표와 혼동행렬 그림 생성 |
| `data/` | 평가 입력 파일(아래 표) |
| `results/` | 평가 결과 파일(아래 표) |
| `docs/` | 명세서, 가이드 슬라이드, 참고 논문 PDF(PDF는 저장소에서 제외) |

### `data/` 파일
| 파일 | 내용 |
|---|---|
| `splits.csv` | 영상 129개의 건물(`building`)과 seed0~3별 역할(train/val/test). 영상 ID는 `건물/…/번호.mp4` 형식(예: `김수환/5547.mp4`) |
| `frame_embeddings_dinov2.npz` | 영상에서 뽑은 프레임 1364장의 DINOv2-base 임베딩(`embeddings`, 1364×1536, 단위벡터), `video_id`, `frame_idx` |
| `video_descriptions.csv` | 영상별 건물, `place_description`, inside·outside 질문과 정답(예/아니오) |

`video_descriptions.csv`는 `metadata.xlsx`에서 한 번 내보낸 것이라 이 저장소에는 만드는 코드가 없습니다. 임베딩은 위 "다른 모델로 시험하기"의 스크립트로 다시 만들 수 있습니다(프레임 이미지 필요).

### `results/` 파일 (`<임베딩>`은 기본 `dinov2`, `<생성기>`는 기본 `claude-haiku-5-5`)
| 파일 | 보여주는 것 |
|---|---|
| `retrieval_<임베딩>.csv` | 명세 ① seed별 Recall@1/2/4·MRR, 평균, 표준편차, 무작위 기준선 |
| `qa_summary_<임베딩>_<생성기>.csv` | 명세 ② seed별 Acc(EchoSight)·Acc(Oracle)과 EchoSight가 고른 설명의 건물 정답률 |
| `qa_calls_<임베딩>_<생성기>.jsonl` | 명세 ② 호출 한 건당 기록(영상·질문·정답·예측·고른 설명·토큰). 요약과 혼동행렬의 원자료 |
| `results_table_<임베딩>_<생성기>.csv` | 위 두 요약을 슬라이드 42 양식으로 합친 표(Seed 1~4, 평균, 표준편차, 기준선) |
| `confusion_matrices_<임베딩>_<생성기>.png` | seed별·조건별(EchoSight·Oracle) 2×2 혼동행렬 그림 8개 |
| `qa_summary_…_spec.csv`, `qa_calls_…_spec.jsonl` | `평가명세서.txt` 방식(예/아니오·주관식 공통 프롬프트, `singleanswer_exact_match` 채점) 결과. seed별 Acc(echo/oracle × binary/sub), 호출 기록(test, seed 0~3 합집합 1회) |
| `results_table_…_spec.csv`, `confusion_matrices_…_spec.png` | 위 `_spec` 결과로 `make_report.py`가 만든 표와 예/아니오 혼동행렬(seed별 + seed 합산, 합산은 중복 포함). 꼬리표 없는 표·그림은 옛 프롬프트 결과로 그대로 둠 |
| `qa_summary_v1_prompt.csv`, `qa_calls_v1_prompt.jsonl` | 프롬프트를 가이드 문구로 고치기 전의 QA 결과(비교용, 공식 결과 아님) |

## 평가 설정 (`docs/명세서.txt` 기준)
- **데이터**: 낮 영상 129개(사진·밤 영상 제외), 8개 건물. 영상 단위로 건물별 비율을 맞춰 train:test = 8:2로 나누고, train을 다시 train:val = 8:2로 나눕니다(영상 수 82/21/26). seed 0·1·2·3 네 번 반복해 평균±표준편차(모집단 표준편차)를 냅니다. 영상 ID가 겹치지 않는지 assert로 확인합니다.
- **모델**: 건물 식별은 DINOv2-base 임베딩, 재정렬기는 `bge-reranker-v2-m3`(추가 학습 없음), 답변은 `claude-haiku-5-5`(명세의 GPT-4 대신). 모든 설정은 기존 값을 그대로 썼고 val로 고른 값이 없습니다. val 영상은 DB에만 들어갑니다.
- 점수는 질의 프레임별로 계산한 뒤 영상 단위로 평균합니다.

## 결과 (공식)

### ① 건물 검색
DB는 train+val 프레임, 질의는 test 프레임. 건물별로 가장 비슷한 프레임의 유사도(max-pooling)로 8개 건물 순위를 매깁니다.

| seed | R@1 | R@2 | R@4 | MRR |
|---|---|---|---|---|
| 0 | 0.746 | 0.863 | 0.992 | 0.846 |
| 1 | 0.789 | 0.896 | 0.978 | 0.872 |
| 2 | 0.782 | 0.919 | 0.989 | 0.874 |
| 3 | 0.819 | 0.893 | 0.962 | 0.883 |
| **평균±표준편차** | **0.784±0.026** | **0.893±0.020** | **0.980±0.012** | **0.869±0.014** |
| 무작위 | 0.125 | 0.250 | 0.500 | 0.340 |

test 영상은 seed마다 26개(질의 프레임 265~284개)입니다.

### ② 예/아니오 QA
test 영상마다 inside·outside 질문 2개(정답은 예/아니오). context는 `place_description`만 씁니다. 프롬프트는 가이드 슬라이드 35~37 문구 그대로입니다(SYSTEM "항상 사용자가 묻는 질문에만 답합니다", 예·아니오 few-shot 각 1개, 각 질문 뒤 "설명 없이 '예' 또는 '아니오'로만 답하세요." + `Short answer is:`). 가이드의 temperature 0은 `claude-haiku-5-5`가 `temperature`를 받지 않아(400 오류) 적용하지 못했습니다.

| 조건 | context |
|---|---|
| **EchoSight** | 질의 사진 → 건물 순위(위와 같은 방식, 자기 영상 제외) → 상위 3개 건물의 영상 설명을 후보로, 건물 확률(softmax, T=0.02)과 재정렬기 점수를 0.5:0.5로 섞어 설명 **1개**를 고름. 자기 영상은 후보에 없음(assert). |
| **Oracle** | 그 질문이 달린 영상 자신의 설명. 검색이 완벽하다고 가정한 **상한** 조건이며, 정답 근거가 설명에 들어 있는 것이 전제입니다. |

영상당 질의 사진은 3장(균등 간격)이고, 점수는 사진×질문을 영상별로 평균한 뒤 영상 평균을 냅니다.

| seed | Acc(EchoSight) | Acc(Oracle) | EchoSight가 고른 설명의 건물이 맞은 비율 |
|---|---|---|---|
| 0 | 0.654 | 0.712 | 0.769 |
| 1 | 0.763 | 0.865 | 0.808 |
| 2 | 0.801 | 0.904 | 0.737 |
| 3 | 0.718 | 0.827 | 0.776 |
| **평균±표준편차** | **0.734±0.055** | **0.827±0.072** | 0.772 |

혼동행렬(4개 seed 합산, 행=정답·열=예측. EchoSight는 사진×질문 단위, Oracle은 질문 단위이며 같은 영상이 여러 seed의 test에 들어가면 중복해서 셉니다):

| EchoSight | 예 | 아니오 |
|---|---|---|
| 정답 예 | 206 | 100 |
| 정답 아니오 | 66 | 252 |

| Oracle | 예 | 아니오 |
|---|---|---|
| 정답 예 | 70 | 32 |
| 정답 아니오 | 4 | 102 |

첫 단어가 예/아니오가 아닌 답("기타")은 오답으로 세는데, 이번 실행에는 없었습니다.

## 해석과 한계
- **EchoSight는 Oracle보다 평균 약 9%p 낮습니다**(seed마다 6~11%p, 같은 방향). 다만 seed마다 영상 26개·질문 52개라 seed 간 표준편차가 5~7%p로 크고, 두 조건의 차이를 검정하지는 않았습니다.
- **Oracle도 100%가 아닙니다.** Oracle 오답을 영상·질문 단위로 중복 없이 세면 164문항 중 30개(18%)입니다. 이 30개를 설명과 비교해 직접 읽고 분류하면 25개는 설명에 정답 근거가 없었고(시설명·호수·상호 등), 3개는 근거가 있는데 모델이 틀렸거나 추론을 못 했으며, 2개는 질문·정답이 모호했습니다. 이 분류는 사람이 읽은 판단이라 경계 사례는 달리 볼 수 있습니다. 근거가 없을 때 모델이 "아니오"로 답하는 경향이 혼동행렬에서 보입니다(정답 "예" 중 Oracle의 31%, EchoSight의 33%가 "아니오").
- **프롬프트 수정 전후 비교**: 처음 프롬프트(SYSTEM·지시문 위치가 달랐음) 결과는 `results/qa_summary_v1_prompt.csv`에 남겨 두었고 평균은 EchoSight 0.720·Oracle 0.803이었습니다. 두 실행에서 Oracle의 같은 문항 164개 중 오답이 33개 → 30개로 바뀌었고, 두 실행에 모두 오답인 문항은 27개입니다. 설명에 근거가 없는 문항에서 모델이 찍은 답이 바뀐 경우가 있어, 프롬프트 차이와 호출 무작위성을 구분하지는 못합니다.
- **`place_description`을 어떻게 썼는지에 따라 해석이 달라집니다.** Oracle은 설명에 정답 근거가 있다는 전제의 상한입니다. 질문을 보고 설명에 내용을 넣었다면 Oracle(과, 같은 건물의 다른 영상 설명을 쓰는 EchoSight)이 실제 서비스보다 높게 나올 수 있는데, 작성 방식을 확인하지 못했습니다.
- 질문·정답이 모호한 문항(다솔 IMG_7277, 니콜스 IMG_7123, 처음 실행에서 틀렸던 밤비노 5403)은 팀의 확인이 필요합니다.
- 마리아관은 낮 영상이 6개뿐이라 test에 1개만 들어갑니다. 건물별 점수는 계산하지 않았고, 계산하더라도 마리아관은 영상 1개에 좌우됩니다.
- 사진 3장, 설명 1개, 건물 확률/재정렬기 가중치 0.5는 임의로 정한 값이며 val로 비교하지 않았습니다.
- temperature를 0으로 고정하지 못했고 같은 프롬프트로 반복 실행한 적도 없어서, 호출 무작위성에서 오는 오차는 재지 못했습니다. 위 표는 한 번 실행한 값입니다.

## 부록: 영상 쌍 6-fold와 fold별 학습 실험 (비공식)
`video_pairs.xlsx`의 영상 쌍 282개(HEIC 제외)를 `eval/make_pair_splits.py`로 **질의 영상 단위** 6 fold로 나눈 평가입니다(`data/pair_splits.csv`, 팀원 update3 분할과 같은 파일). 영상마다 test 질의가 되는 fold가 정확히 하나이고, 같은 group의 영상은 서로 다른 fold에 들어갑니다(test 질의 영상 fold별 19/20/20/20/20/20개, 합계 119개). 흐름은 질의 사진 → DINOv2 영상별 최대 유사도 상위 5개 → 재정렬기로 설명 1개 → Claude입니다.
```
python eval/finetune_reranker_pair.py --lr 1e-4 --epochs 4                                   # fold마다 재정렬기 LoRA 학습 (--dry: 학습 질문 수만)
python eval/train_projection_pair.py                                                         # fold마다 DINOv2 위 투영층 학습 (CPU 약 1분)
python eval/evaluate_retrieval_qapair_reranker_kfold.py --reranker bge-ft-lrpairq0.0001-ep4  # 검색 Hit@k·MRR (API 없음)
python eval/evaluate_qa_pair_kfold.py --reranker bge-ft-lrpairq0.0001-ep4                    # QA (저장된 호출 기록이 있으면 새로 부르지 않음)
python eval/evaluate_qa_pair_kfold.py --embeddings dinov2proj-r32 --reranker bge-ft-lrpairq0.0001-ep4   # 투영층 + 재정렬기
python eval/evaluate_qa_pair_kfold.py --embeddings dinov2proj-r32 --no-rerank                           # 투영층만 (이미지 1위)
```
- 누수 차단(팀 공통 규칙, 코드의 `[LEAK-RULE]` 주석): fold마다 **test 질의 영상**은 학습 질의·정답·오답 어디에도 쓰지 않고, 질의나 지식이 test 질의 영상인 쌍도 뺍니다. 같은 group의 나머지 영상끼리의 쌍은 학습에 남습니다. 재정렬기 학습 질문은 fold별 384/372/372/372/376/376개(합계 2,252)입니다. 투영층도 test 질의 영상만 뺍니다.
- 한계: 재정렬기 입력은 글뿐인데, test 질의 영상 119개 중 27개는 같은 fold에서 학습 질의로 남은 같은 group 영상과 설명이 완전히 같고, 72개는 문자 유사도(difflib) .9 이상입니다. 그래서 재정렬기 학습 효과에는 같은 설명을 학습에서 본 영향이 섞여 있을 수 있습니다.
- 비교 기준은 같은 경로의 학습 전 어댑터(`ep0`, fold 어댑터는 fp32로 계산, 사전학습 bge와 같은 점수)입니다. 학습률·에폭은 test 결과를 보기 전에 이전 실험 값(1e-4, 4에폭)으로 정했습니다.
- 투영층: 고정된 DINOv2 임베딩 x에 `z = normalize(x + B·A·x)`(A 1536→32, B 32→1536, B는 0으로 시작해 학습 전 = DINOv2)를 fold마다 학습합니다. 같은 group의 다른 영상 프레임을 정답으로 하는 대조학습이고, 에폭은 학습 group 20%를 뗀 내부 검증으로 고릅니다(fold 1~6: 0/0/22/54/37/13). fold 1·2는 0에폭이 골라져 DINOv2와 같습니다. 결과 `data/frame_embeddings_dinov2proj-r32_fold<f>.npz`는 용량 때문에 올리지 않았고, 같은 명령으로 똑같이 다시 만들어집니다(seed = fold).

| 구성 (6 fold 평균) | Hit@1 | MRR | QA binary | QA sub |
|---|---|---|---|---|
| 이미지 1위만 (재정렬 없음) | .521 | .640 | .657 | .376 |
| 투영층만 (재정렬 없음) | .515 | .633 | .700 | .383 |
| 재정렬기 학습 전(`ep0`, 원래 팀 구성) | .487 | .624 | .692 | .412 |
| LoRA 4에폭(`lrpairq` ep4) | .500 | .634 | .737 | .434 |
| 투영층 + `lrpairq` ep4 | .496 | .624 | .739 | .430 |

- 위 표의 Hit@k·MRR·Binary·Sub 중 **이미지 1위만, 학습 전, LoRA ep4 세 줄은 팀 보고서 표 1·2의 값**입니다(fold 평균). 학습 전·이미지 1위만의 Binary·Sub는 팀원이 같은 설정으로 다시 돌린 값이고, 이 저장소의 `results/`에 있는 같은 구성의 실행(이미지 1위만 .690/.378, `ep0` .719/.416)과 생성(Claude 호출) 단계에서 차이가 납니다. 검색 지표(Hit@k·MRR)는 거의 같습니다. 투영층 두 줄은 이 저장소의 실행 값입니다.
- 재정렬기 자체(이미지 1위만 → `ep0`): Binary .657→.692, Sub .376→.412, Hit@1 .521→.487(보고서 표 1).
- LoRA 학습(`ep0` → LoRA ep4): Binary .692→.737(+4.5%p), Sub .412→.434(+2.2%p), Hit@1 .487→.500(보고서 표 2). 질의 영상 119개 bootstrap 95% 구간(보고서 표 7)은 Binary +4.6 [+2.1, +7.3], Sub +2.1 [−1.0, +5.4], 건물 정답률 +4.0 [+1.5, +6.7]이라, **건물 정답률과 Binary에서 향상이 뚜렷하고 Sub는 0을 포함해 확실하지 않습니다.** 정답 증가는 선택된 영상이 바뀐 샘플(1,365개)과 안 바뀐 샘플(3,667개) 양쪽에 섞여 있고, 학습 전·후의 정확도 차이에는 생성 실행 차이가 섞였을 수 있습니다(건물 정답률·Hit@1은 검색만이라 영향 없음).
- 투영층은(이 저장소 실행끼리의 비교) 재정렬 없이(sub +0.5%p, 구간 −1.3~+2.2), `lrpairq`와 함께(ep4 대비 sub −0.4%p, 구간 −1.9~+1.2) 모두 차이가 없었습니다. fold 1·2는 투영층이 학습되지 않아 결과가 같고, 나머지 4개 fold도 오르내림이 섞였습니다.
- 95% 구간은 fold 안에서 질의 영상을 다시 뽑는 bootstrap(2,000회)입니다. 같은 test fold를 여러 방법에 반복해 쓴 결과이고, 질의끼리 완전히 독립이 아닙니다. QA는 Claude를 한 번 호출한 결과입니다.
- 이전 분할(쌍 단위, 누수 규칙 `lrpair`·`lrpairg`)의 결과는 `results/pair_split_v1/`에 있고 코드는 git `15c4a53`에 있습니다. 분할이 달라 위 표와 직접 비교할 수 없습니다. 다른 이미지 인코더(clip·siglip·dinov2-large) 비교도 이전 분할에서만 했습니다(`results/pair_split_v1/kfold/`, DINOv2-base보다 나은 것이 없었음).
