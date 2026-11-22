"""QA 평가(명세 ②): test 영상마다 예/아니오 질문 2개(inside, outside)와 주관식 질문 2개(inside_sub, outside_sub, 정답이 있는 영상만).
근거는 영상 설명(place_description)만 쓴다. 프롬프트와 채점은 평가명세서.txt 그대로(채점 코드는 eval/qa_metric.py).
채점은 기록에 저장된 정답이 아니라 현재 data/video_descriptions.csv의 정답으로 한다.
조건 oracle: 질문이 달린 영상 자신의 설명.
조건 echo: 질의 사진 → 상위 3개 건물의 다른 영상 설명을 후보로 → 건물 확률과 재정렬기 점수를 0.5:0.5로 섞어 1개 선택(자기 영상 제외).
영상 단위 평균 정확도(seed별, binary와 sub 따로) → 평균±표준편차, binary 혼동행렬(seed 합산).
실행: python eval/evaluate_qa.py [seed ...] [--embeddings 이름] [--generator 이름] [--reranker 이름]
        [--split test|val] [--candidates 건물 수] [--alpha 0~1] [--conditions echo oracle] [--dry-run]   (seed 기본 0 1 2 3, 나머지 기본 test 3 0.5, 두 조건 모두)
--dry-run은 호출할 건수만 세고 호출·채점 없이 끝낸다. --conditions oracle은 oracle만 부른다(재정렬기를 돌리지 않아 빠르다).
기본값이 아닌 split·candidates·alpha는 결과 파일 이름에 꼬리표(val, k5, a0.3)가 붙는다. 하이퍼파라미터는 val로 고르고 test는 마지막에 한 번만 본다.
호출 기록은 results/qa_calls_<임베딩>_<생성기>_<프롬프트>[_꼬리표].jsonl에 쌓이고, 다시 실행하면 이미 있는 호출은 건너뛴다.
<프롬프트>는 PROMPT_VERSION("spec")이다. 프롬프트가 다른 옛 기록(꼬리표 없는 파일)은 읽지도 재사용하지도 않는다.
같은 임베딩·생성기·프롬프트의 다른 기록 파일에 같은 (조건, 영상, 질문 종류, 질문 문장, 고른 설명) 호출이 있으면 새로 부르지 않고 그 결과를 가져온다("reused").
기본 생성기 claude-haiku-5-5는 환경변수 ANTHROPIC_API_KEY가 필요하다(새로 호출할 때만).
"""
import argparse
import json
import glob
import math
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import numpy as np

from data_loading import (DEFAULT_GENERATOR, SEEDS, add_embeddings_argument, load_descriptions, load_frames, load_splits,
                          result_path)
from generators import make_generator
from qa_metric import preprocess_answer, singleanswer_exact_match
from reranker import DEFAULT_RERANKER, make_reranker, minmax

BINARY_TYPES = ("inside", "outside")  # 이름을 바꾸면 기존 기록의 key와 맞지 않는다
SUB_TYPES = ("inside_sub", "outside_sub")
QUESTION_TYPES = BINARY_TYPES + SUB_TYPES
PROMPT_VERSION = "spec"
PHOTOS_PER_VIDEO = 3
CANDIDATE_BUILDINGS = 3
PHOTO_WEIGHT = 0.5
SPLITS = ("test", "val")
SOFTMAX_TEMPERATURE = 0.02
ANSWERS = ("예", "아니오", "기타")
CONDITIONS = ("echo", "oracle")

# 프롬프트는 평가명세서.txt 그대로, 예/아니오·주관식 공통 (temperature는 생성기가 정한다: claude-haiku-5-5는 0을 지원하지 않아 기본값)
SYSTEM_PROMPT = (
    "당신은 주어진 Context만 근거로 사용자의 질문에 짧게 답합니다. "
    "질문에 대한 답 외에는 아무것도 출력하지 마세요."
)

ANSWER_INSTRUCTION = (
    "질문이 '예' 또는 '아니오'로 답할 수 있는 질문이면 설명 없이 '예' 또는 '아니오'로만 답하세요. "
    "그렇지 않은 질문이면 Context에서 답이 되는 부분을 가능한 한 짧게, 고치지 말고 그대로 인용해 답하세요. "
    "문장으로 만들거나 '입니다', '이다' 같은 어미를 붙이지 마세요."
)

FEW_SHOT_EXAMPLES = (
    # 예/아니오 질문 - 예
    "Context: 알프스산맥의 남쪽은 코모 호수와 맞닿아 있다.\n"
    "Question: 이 산은 코모 호수 안에 있거나 그 옆에 있나요?\n" + ANSWER_INSTRUCTION + "\nShort answer is: 예\n\n"
    # 예/아니오 질문 - 아니오
    "Context: 에펠탑은 프랑스 파리의 센강 근처에 있다.\n"
    "Question: 이 건물은 이탈리아 로마에 있나요?\n" + ANSWER_INSTRUCTION + "\nShort answer is: 아니오\n\n"
    # 주관식 질문 - 장소
    "Context: 에펠탑은 프랑스 파리의 센강 근처에 있다.\n"
    "Question: 이 건물은 어느 강 근처에 있나요?\n" + ANSWER_INSTRUCTION + "\nShort answer is: 센강\n\n"
    # 주관식 질문 - '~나요?'로 끝나도 내용을 묻는 질문
    "Context: 이 도서관의 1층에는 북카페와 신문 열람실이 있고, 2층은 일반 자료실이다.\n"
    "Question: 이 건물 1층에는 무엇이 있나요?\n" + ANSWER_INSTRUCTION + "\nShort answer is: 북카페와 신문 열람실\n\n"
)


def binary_label(answer):
    """혼동행렬용: 명세서 전처리 결과가 예/아니오면 그대로, 아니면 '기타'."""
    answer = preprocess_answer(answer)
    return answer if answer in ("예", "아니오") else "기타"


def build_prompt(context, question):
    return f"{FEW_SHOT_EXAMPLES}Context: {context}\nQuestion: {question}\n{ANSWER_INSTRUCTION}\nShort answer is:"


def questions_of(descriptions, video_id, kinds=BINARY_TYPES):
    """(질문 종류, 질문, 정답) 목록. 정답이 빈 질문(주관식이 아직 없는 영상)은 뺀다.
    기본은 예/아니오 2종: 실험 5 스크립트(offline_eval·score_matrix 등)가 이 기본값을 쓴다."""
    row = descriptions.loc[video_id]
    return [(kind, row[f"query_{kind}"], str(row[f"ground_truth_{kind}"]).strip()) for kind in kinds
            if pd.notna(row[f"query_{kind}"]) and pd.notna(row[f"ground_truth_{kind}"])]


def building_probabilities(query_embedding, other_embeddings, other_buildings, buildings):
    similarity = other_embeddings @ query_embedding
    best = {building: similarity[other_buildings == building].max() for building in buildings}
    ranked = sorted(best, key=best.get, reverse=True)
    weights = {building: math.exp((best[building] - best[ranked[0]]) / SOFTMAX_TEMPERATURE) for building in buildings}
    return ranked, {building: weight / sum(weights.values()) for building, weight in weights.items()}


def pick_description(photo, question, candidates, probability, building_of_video, descriptions, reranker, rerank_cache,
                     photo_weight, seed=None):
    cache_key = (photo if reranker.uses_photo else None, question, tuple(candidates), seed)
    if cache_key not in rerank_cache:
        reranker.load()
        texts = [descriptions.at[candidate, "place_description"] for candidate in candidates]
        rerank_cache[cache_key] = minmax(reranker.score(photo, question, texts, seed))
    scores = [photo_weight * probability[building_of_video[candidate]] + (1 - photo_weight) * rerank
              for candidate, rerank in zip(candidates, rerank_cache[cache_key])]
    return candidates[int(np.argmax(scores))]


def oracle_job(video, kind, question, truth, descriptions):
    return {"key": f"oracle|{video}|-|{kind}", "cond": "oracle", "video": video, "frame": "-", "qtype": kind,
            "question": question, "gt": truth, "prompt": build_prompt(descriptions.at[video, "place_description"], question)}


def echo_job(key, video, frame_idx, kind, question, truth, picked, building_of_video, descriptions, seed=None):
    job = {"key": key, "cond": "echo", "video": video, "frame": frame_idx, "qtype": kind, "question": question, "gt": truth,
           "pick": picked,
           "pick_building_ok": building_of_video[picked] == building_of_video[video],
           "prompt": build_prompt(descriptions.at[picked, "place_description"], question)}
    return job if seed is None else {**job, "seed": seed}


def build_jobs(test_videos, splits, frames, embeddings, descriptions, reranker, finished_keys=(),
               candidate_buildings=CANDIDATE_BUILDINGS, photo_weight=PHOTO_WEIGHT, rerank_cache=None, seed=None,
               conditions=CONDITIONS):
    """호출할 작업 목록. echo 작업 중 finished_keys에 있는 것은 (재정렬기를 돌리지 않으려고) 만들지 않는다.
    seed는 seed마다 따로 학습한 재정렬기(uses_seed)일 때만 주고, 그러면 echo 키·기록에 seed가 붙는다."""
    building_of_video = dict(zip(splits.video_id, splits.building))
    buildings = sorted(set(building_of_video.values()))
    videos_of_building = {building: sorted(splits.video_id[splits.building == building]) for building in buildings}
    frame_video = frames.video_id.to_numpy()
    frame_building = frames.video_id.map(building_of_video).to_numpy()
    rerank_cache = {} if rerank_cache is None else rerank_cache  # 여러 설정을 이어 돌릴 때 재정렬 점수를 공유
    jobs = []

    for video in test_videos:
        questions = questions_of(descriptions, video, QUESTION_TYPES)
        if "oracle" in conditions:
            jobs += [oracle_job(video, kind, question, truth, descriptions) for kind, question, truth in questions]
        if "echo" not in conditions:
            continue  # 재정렬기(GPU)를 돌리지 않는다

        own_frames = np.where(frame_video == video)[0]
        photo_positions = np.linspace(0, len(own_frames) - 1, PHOTOS_PER_VIDEO).round().astype(int)
        for query_index in own_frames[photo_positions]:
            frame_idx = int(frames.frame_idx.iloc[query_index])
            is_other = frame_video != video
            ranked, probability = building_probabilities(embeddings[query_index], embeddings[is_other],
                                                         frame_building[is_other], buildings)
            candidates = [candidate for building in ranked[:candidate_buildings]
                          for candidate in videos_of_building[building] if candidate != video]
            for kind, question, truth in questions:
                key = f"echo|{video}|{frame_idx}|{kind}" if seed is None else f"echo|s{seed}|{video}|{frame_idx}|{kind}"
                if key in finished_keys:
                    continue
                picked = pick_description((video, frame_idx), question, candidates, probability, building_of_video,
                                          descriptions, reranker, rerank_cache, photo_weight, seed)
                assert picked != video
                jobs.append(echo_job(key, video, frame_idx, kind, question, truth, picked, building_of_video, descriptions, seed))
    return jobs


def call_model(generator, job):
    output = generator.generate(SYSTEM_PROMPT, job["prompt"])
    record = {key: value for key, value in job.items() if key != "prompt"}
    return {**record, "raw": output["text"].strip(), "tok_in": output["tok_in"], "tok_out": output["tok_out"]}


def load_finished_calls(calls_path):
    if not os.path.exists(calls_path):
        return {}
    with open(calls_path, encoding="utf-8") as file:
        return {record["key"]: record for record in map(json.loads, file)}


def load_reusable_calls(embeddings_name, generator_name):
    """같은 임베딩·생성기·프롬프트의 모든 기록 파일에서 (조건, 영상, 질문 종류, 질문 문장, 고른 설명) → 호출 결과를 모은다."""
    reusable = {}
    prefix = result_path("qa_calls", embeddings_name, generator_name, PROMPT_VERSION, extension="jsonl")[:-len(".jsonl")]
    for path in sorted(glob.glob(prefix + "*.jsonl")):
        for record in load_finished_calls(path).values():
            reusable.setdefault(call_identity(record), record)
    return reusable


def call_identity(record):
    return record["cond"], record["video"], record["qtype"], record["question"], record.get("pick")


def run_calls(generator, todo, calls_path, finished):
    """todo의 작업을 생성기로 호출하고, 끝나는 대로 calls_path에 한 줄씩 저장하며 finished에도 넣는다."""
    with ThreadPoolExecutor(generator.max_workers) as pool, open(calls_path, "a", encoding="utf-8") as file:
        for record in pool.map(lambda job: call_model(generator, job), todo):
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            finished[record["key"]] = record


def reuse_calls(jobs, finished, reusable, calls_path):
    """jobs 중 reusable에 같은 호출이 있는 것은 그 결과를 복사해 기록하고, 새로 불러야 할 작업만 돌려준다."""
    todo = []
    with open(calls_path, "a", encoding="utf-8") as file:
        for job in jobs:
            if job["key"] in finished:
                continue
            old = reusable.get(call_identity(job))
            if old is None:
                todo.append(job)
                continue
            record = {**{key: value for key, value in old.items() if key != "seed"}, **{key: value for key, value in job.items() if key != "prompt"}, "reused": True}
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            finished[record["key"]] = record
    return todo


def summarize(finished, splits, descriptions, seeds, split="test", by_seed=False):
    results = pd.DataFrame(finished.values())
    # 기록에 저장된 gt가 아니라 현재 csv의 정답으로 채점한다 (정답을 고쳐도 다시 호출할 필요가 없게)
    results["truth"] = [str(descriptions.at[video, f"ground_truth_{kind}"]).strip()
                        for video, kind in zip(results.video, results.qtype)]
    results["correct"] = singleanswer_exact_match(results.truth.to_numpy(), results.raw.to_numpy())
    results["pick_building_ok"] = results.get("pick_building_ok", np.nan)  # oracle만 돌렸을 때는 열이 없다
    results["family"] = np.where(results.qtype.isin(BINARY_TYPES), "binary", "sub")
    confusion = {cond: pd.DataFrame(0, index=["예", "아니오"], columns=list(ANSWERS)) for cond in CONDITIONS}
    rows = []
    for seed in seeds:
        test_videos = set(splits.video_id[splits[f"seed{seed}"] == split])
        in_seed = results[results.video.isin(test_videos)]
        if by_seed:  # seed별 재정렬기의 echo 기록은 해당 seed 것만 쓴다 (다른 재정렬기는 재사용 기록에 딸려온 seed 꼬리표가 있어도 무시)
            in_seed = in_seed[(in_seed.cond != "echo") | (in_seed.seed == seed)]
        row = {"seed": seed}
        for cond in CONDITIONS:
            of_cond = in_seed[in_seed.cond == cond]
            for family in ("binary", "sub"):
                of_family = of_cond[of_cond.family == family]
                row[f"Acc({cond},{family})"] = of_family.groupby("video").correct.mean().mean()
            binary = of_cond[of_cond.family == "binary"]
            labels = binary.raw.map(binary_label)
            for truth in ("예", "아니오"):
                for pred in ANSWERS:
                    confusion[cond].loc[truth, pred] += ((binary.truth == truth) & (labels == pred)).sum()
        row["sub 영상 수"] = in_seed[in_seed.family == "sub"].video.nunique()
        row["픽 건물 정답률"] = in_seed[in_seed.cond == "echo"].groupby("video").pick_building_ok.mean().mean()
        rows.append(row)
    table = pd.DataFrame(rows).set_index("seed")
    mean, std = table.mean(), table.std(ddof=0)
    table.loc["mean"], table.loc["std"] = mean, std
    return table, confusion


def check_scoring():
    assert list(singleanswer_exact_match(["예", "아니오", "센강", "4층"], ["네, 맞습니다.", "아니요", "센강입니다", "4~15층"])) == \
        [True, True, True, False]
    assert list(singleanswer_exact_match(["존재한다.", "있다.", "존재하지 않는다."], ["예", "존재한다", "아니오"])) == [True, True, True]
    assert [binary_label(a) for a in ("예.", "아니오", "모르겠다", "")] == ["예", "아니오", "기타", "기타"]


def main():
    check_scoring()
    parser = argparse.ArgumentParser(description="명세 ② 예/아니오 QA 평가")
    parser.add_argument("seeds", nargs="*", type=int, default=list(SEEDS))
    add_embeddings_argument(parser)
    parser.add_argument("--generator", default=DEFAULT_GENERATOR, help="eval/generators.py의 make_generator가 아는 이름")
    parser.add_argument("--reranker", default=DEFAULT_RERANKER, help="eval/reranker.py의 make_reranker가 아는 이름")
    parser.add_argument("--split", default="test", choices=SPLITS, help="질문을 평가할 영상 분할 (하이퍼파라미터는 val로 고른다)")
    parser.add_argument("--candidates", type=int, default=CANDIDATE_BUILDINGS, help="후보로 삼는 상위 건물 수 (1~8)")
    parser.add_argument("--alpha", type=float, default=PHOTO_WEIGHT, help="건물 확률의 가중치 (재정렬 점수는 1-alpha)")
    parser.add_argument("--dry-run", action="store_true", help="호출할 건수만 세고 끝낸다")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS,
                        help="부를 조건 (예: --conditions oracle 이면 echo를 만들지도 부르지도 않는다)")
    args = parser.parse_args()
    generator, reranker = make_generator(args.generator), make_reranker(args.reranker)
    assert 1 <= args.candidates <= 8 and 0 <= args.alpha <= 1, "--candidates는 1~8, --alpha는 0~1"
    tags = (args.embeddings, args.generator, PROMPT_VERSION) + (() if args.reranker == DEFAULT_RERANKER else (args.reranker,))
    tags += (() if args.split == "test" else (args.split,)) + (() if args.candidates == CANDIDATE_BUILDINGS else (f"k{args.candidates}",))
    tags += () if args.alpha == PHOTO_WEIGHT else (f"a{args.alpha:g}",)
    calls_path = result_path("qa_calls", *tags, extension="jsonl")
    summary_path = result_path("qa_summary", *tags, extension="csv")

    splits, (frames, embeddings), descriptions = load_splits(), load_frames(args.embeddings), load_descriptions()
    for video in splits.video_id:
        assert all(truth in ("예", "아니오") for _, _, truth in questions_of(descriptions, video, BINARY_TYPES))

    finished = load_finished_calls(calls_path)
    groups = [[seed] for seed in args.seeds] if reranker.uses_seed else [args.seeds]  # seed별 재정렬기는 seed마다 따로 작업을 만든다
    jobs, rerank_cache = {}, {}
    for group in groups:
        videos = sorted({video for seed in group for video in splits.video_id[splits[f"seed{seed}"] == args.split]})
        for job in build_jobs(videos, splits, frames, embeddings, descriptions, reranker, finished_keys=finished,
                              candidate_buildings=args.candidates, photo_weight=args.alpha, rerank_cache=rerank_cache,
                              seed=group[0] if reranker.uses_seed else None, conditions=args.conditions):
            jobs.setdefault(job["key"], job)
    jobs = list(jobs.values())
    # dry-run은 재사용 기록도 파일에 쓰지 않는다
    todo = reuse_calls(jobs, finished, load_reusable_calls(args.embeddings, args.generator),
                       os.devnull if args.dry_run else calls_path)
    reused = sum(1 for record in finished.values() if record.get("reused"))
    print(f"호출 {len(todo)}건 (기록에 이미 있는 호출 {len(finished)}건, 그중 다른 설정에서 가져온 것 {reused}건)", flush=True)
    if args.dry_run:
        print(pd.Series([(job["cond"], job["qtype"]) for job in todo], dtype=object).value_counts().to_string())
        return

    if todo:
        generator.load()
        run_calls(generator, todo, calls_path, finished)
    spent = [record for record in finished.values() if not record.get("reused")]
    tokens_in, tokens_out = sum(record["tok_in"] for record in spent), sum(record["tok_out"] for record in spent)
    print(f"누적 토큰 입력 {tokens_in:,} / 출력 {tokens_out:,}")

    table, confusion = summarize(finished, splits, descriptions, args.seeds, args.split, reranker.uses_seed)
    print(table.round(3).to_string())
    for cond, matrix in confusion.items():
        print(f"\nConfusion Matrix ({cond}, 행=정답·열=예측, seed 합산)\n{matrix.to_string()}")
    table.round(6).to_csv(summary_path, encoding="utf-8-sig")  # make_report가 소수 3자리로 다시 반올림하므로 4자리로 자르면 이중 반올림이 생긴다


if __name__ == "__main__":
    main()
