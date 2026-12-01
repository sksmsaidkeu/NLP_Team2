"""영상 쌍 QA 평가: video_pairs.xlsx의 pairs 시트(HEIC 제외)에서 video_id_1을 질의 영상, video_id_2를 지식(정답) 영상으로 본다.
pairs 시트는 group별 순열이라 질의 영상의 지식 영상 = 같은 group의 나머지 영상 전부다. 설명 덮어쓰기, 픽 성공, top-k 포함 모두
이 group 단위 정답 집합으로 한다 (결과 파일 꼬리표 group).
질의 영상마다 (프레임 전부) × (질문 4종: 예/아니오 inside·outside, 주관식 inside_sub·outside_sub) 샘플을 만든다.
질문과 정답은 질의 영상의 것이고, 정답이 빈 질문은 뺀다(evaluate_qa.questions_of).
지식 영상 설명 덮어쓰기: 질의 영상마다 그 지식 영상들의 설명(place_description)을 질의 영상의 설명으로 바꿔 둔 DB를 쓴다
(질문이 질의 영상 설명으로 만들어져서, 지식 영상 원래 설명에는 답이 없을 수 있기 때문). 재정렬 후보 텍스트와 답의 근거 모두 이 DB를 쓴다.
조건 echo: 샘플의 프레임 임베딩으로 자기 영상을 뺀 영상마다 '그 영상 프레임들과의 최대 코사인 유사도'를 구해 상위 5개 영상을 가져오고,
          재정렬기(기본 bge-reranker-v2-m3)로 질문과 각 영상 설명의 점수를 매기고, EchoSight처럼 영상 유사도와 섞은
          alpha × minmax(영상 최대 코사인 유사도) + (1 - alpha) × minmax(재정렬 점수)로 1개를 고른다 → 그 설명으로 답한다.
          (minmax는 후보 5개 안에서 0~1로 맞춘다. --alpha 기본 0.5, 0이면 재정렬 점수만 쓴다.)
          고른 영상이 지식 영상이면 질의 영상 설명으로, 아니면 그 영상 원래 설명으로 답하게 된다.
          --no-rerank이면 재정렬 없이 최대 코사인 유사도 1등 영상을 바로 고른다.
조건 oracle: 지식 영상(정답 영상 id)의 설명, 즉 덮어쓴 질의 영상 설명으로 답한다 (질문마다 1번).
프롬프트는 evaluate_qa.py(평가명세서.txt, PROMPT_VERSION spec) 그대로, 채점은 eval/qa_metric.py의 전처리 후 완전 일치이며
기록에 저장된 정답이 아니라 현재 data/video_descriptions.csv의 정답으로 한다.
샘플 → 질의 영상 평균 → 전체 평균으로 정확도를 binary(예/아니오)와 sub(주관식) 따로 내고, echo가 고른 영상이 지식 영상 중 하나인
비율(픽 성공률)과 최대 코사인 유사도 상위 4개 안에 지식 영상이 하나라도 있었던 비율(top4 포함률, 재정렬 전 retrieval Hit@4와 같은 정의), binary 혼동행렬도 같이 낸다.
실행: python eval/evaluate_qa_pair_all.py [--embeddings 이름] [--generator 이름] [--reranker 이름] [--top 5] [--alpha 0.5]
        [--no-rerank] [--dry-run] [--no-batch]
Claude 생성기는 기본으로 Message Batches API(표준 가격의 50%, 보통 1시간 안, 최대 24시간)로 부른다. --no-batch는 바로 부른다.
배치 id는 results/qa_pair_batch_*.json에 저장되어, 기다리다 중단해도 다시 실행하면 같은 배치를 이어서 기다린다.
실패(errored·expired)한 요청은 기록에 남지 않으므로 다시 실행하면 그것만 새 배치로 보낸다.
기록(꼬리표 a<alpha> = 영상 유사도 가중치, qdesc = 덮어쓴 DB):
      results/qa_pair_picks_<임베딩>_top<k>[_재정렬기]_a<alpha>_qdesc_group.csv (재정렬 결과, 있으면 재사용),
      results/qa_pair_calls_<임베딩>_<생성기>_spec_qdesc_group.jsonl (생성기 호출, 같은 (조건, 질의 영상, 질문 종류, 근거 영상)은
      한 번만 부르고 다시 실행하면 건너뛴다. 재정렬 방식이 달라도 같은 영상을 고르면 공유한다. 예전 기록
      ..._spec_qdesc.jsonl(조합 쌍 정답으로 덮어쓴 DB)과 ..._spec.jsonl(덮어쓰기 전)에서 근거 설명이 지금과 같은 호출은
      가져와 다시 부르지 않는다: reuse_calls),
      results/qa_pair_summary_<임베딩>_<생성기>_spec_<top<k>[_재정렬기]_a<alpha> | max>_qdesc_group.csv
기본 생성기 claude-haiku-5-5는 환경변수 ANTHROPIC_API_KEY가 필요하다(새로 호출할 때만). 재정렬기는 torch·sentence-transformers가 필요하다.
"""
import argparse
import json
import os
import time

import pandas as pd
import numpy as np

from data_loading import (DEFAULT_GENERATOR, add_embeddings_argument, load_descriptions, load_frames, load_splits,
                          result_path)
from evaluate_qa import (ANSWERS, BINARY_TYPES, PROMPT_VERSION, QUESTION_TYPES, SYSTEM_PROMPT, binary_label, build_prompt,
                         check_scoring, load_finished_calls, questions_of, run_calls)
from evaluate_retrieval_qapair_all import PAIRS_TAG, combination_gt, load_pairs, video_max_scores
from qa_metric import singleanswer_exact_match
from reranker import DEFAULT_RERANKER, make_reranker, minmax

TOP_VIDEOS = 5
VIDEO_WEIGHT = 0.5  # alpha: 영상 유사도 가중치 (EchoSight test_reranker.py의 alpha_1 = 0.5, evaluate_qa.py의 PHOTO_WEIGHT와 같은 값)
CONTAIN_K = 4  # top-k 포함률의 k (retrieval Hit@4와 맞춤, 재정렬 후보 수 --top과는 별개)
BATCH_MAX_TOKENS = 2048  # generators.ClaudeGenerator와 같은 요청 설정
BATCH_POLL_SECONDS = 60


def make_samples(pairs, frames, descriptions):
    """질의 영상 × 프레임 × 질문 종류 샘플 표."""
    rows = []
    for query in sorted(pairs["query"].unique()):
        questions = questions_of(descriptions, query, QUESTION_TYPES)
        for frame_index in np.where(frames.video_id.to_numpy() == query)[0]:
            for kind, question, truth in questions:
                rows.append({"query": query, "frame_index": frame_index, "frame": int(frames.frame_idx.iloc[frame_index]),
                             "qtype": kind, "question": question, "gt": truth})
    return pd.DataFrame(rows)


def retrieve_top(samples, frames, embeddings, top):
    """샘플마다 자기 영상을 뺀 영상 중 최대 코사인 유사도 상위 top개 영상과 그 유사도 (프레임마다 한 번만 계산)."""
    frame_video = frames.video_id.to_numpy()
    videos = np.array(sorted(set(frame_video)))
    top_of_frame = {}
    for frame_index, query in samples[["frame_index", "query"]].drop_duplicates().itertuples(index=False):
        scores = video_max_scores(embeddings[[frame_index]] @ embeddings.T, frame_video, videos)[0]
        scores[videos == query] = -np.inf  # 자기 영상 제외
        order = np.argsort(-scores, kind="stable")[:top]
        top_of_frame[frame_index] = (list(videos[order]), [float(score) for score in scores[order]])
    tops = samples.frame_index.map(top_of_frame)
    return tops.str[0], tops.str[1]


def retrieve_top_videos(samples, frames, embeddings, top):
    """retrieve_top에서 영상만."""
    return retrieve_top(samples, frames, embeddings, top)[0]


def mix_scores(similarities, rerank_scores, alpha):
    """EchoSight식 점수 섞기: alpha × 영상 유사도 + (1 - alpha) × 재정렬 점수. 두 점수의 범위가 달라서(코사인 유사도 vs 재정렬기 logit)
    후보 안에서 각각 minmax로 0~1에 맞춘 뒤 섞는다. alpha=0이면 재정렬 점수만, 1이면 영상 유사도만 쓴다."""
    return alpha * minmax(similarities) + (1 - alpha) * minmax(rerank_scores)


def knowledge_text(query, video, descriptions, gt_videos):
    """질의 영상 query 입장의 DB에서 video의 설명: 지식 영상이면 질의 영상 설명으로 덮어쓰고, 아니면 원래 설명."""
    return descriptions.at[query if video in gt_videos[query] else video, "place_description"]


def rerank_picks(samples, descriptions, gt_videos, reranker, alpha):
    """샘플마다 상위 영상들의 설명(덮어쓴 DB)을 질문으로 재정렬하고 영상 유사도와 섞어(mix_scores) 1개를 고른다.
    재정렬 점수는 같은 (질의 영상, 질문, 후보 목록)이면 한 번만 계산한다 (덮어쓴 설명이 질의 영상마다 달라서 질의 영상도 키에 넣고,
    사진을 쓰는 재정렬기면 사진도 넣는다). 영상 유사도는 프레임마다 달라서 섞기는 샘플마다 한다."""
    reranker.load()
    cache = {}
    picks = []
    for query, frame, question, candidates, similarities in zip(samples["query"], samples.frame, samples.question,
                                                                samples.top_videos, samples.top_scores):
        photo = (query, frame)
        key = (photo if reranker.uses_photo else query, question, tuple(candidates))
        if key not in cache:
            texts = [knowledge_text(query, video, descriptions, gt_videos) for video in candidates]
            cache[key] = reranker.score(photo, question, texts)
        picks.append(candidates[int(np.argmax(mix_scores(similarities, cache[key], alpha)))])
    print(f"재정렬 {len(cache)}건 (샘플 {len(samples)}개), alpha {alpha:g}", flush=True)
    return picks


def text_video(query, context_video, gt_videos):
    """덮어쓴 DB에서 질의 영상 query 입장의 근거 영상 context_video 설명이 실제로 누구의 설명인지 (knowledge_text와 같은 규칙)."""
    return query if context_video in gt_videos.get(query, ()) else context_video


def reuse_calls(old_path, calls_path, finished, old_gt, gt_videos):
    """예전 기록(정답 집합 old_gt로 덮어쓴 DB, 덮어쓰기 전이면 old_gt={})에서 근거 설명이 지금 DB와 같은 호출을 가져와
    calls_path에도 남긴다. 근거는 기록의 context(lavis는 '영상#섹션', oracle은 질의 영상)로 알아낸다."""
    def same_text(record):
        query, video = record["video"], record["context"].split("#")[0]
        return text_video(query, video, old_gt) == text_video(query, video, gt_videos)
    reused = [record for key, record in load_finished_calls(old_path).items() if key not in finished and same_text(record)]
    with open(calls_path, "a", encoding="utf-8") as file:
        for record in reused:
            record = {**record, "reused": True}
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            finished[record["key"]] = record
    return len(reused)


def load_or_make_picks(pairs, frames, embeddings, descriptions, gt_videos, top, picks_path, dry_run, reranker=None,
                       alpha=VIDEO_WEIGHT):
    """reranker가 None이면 재정렬 없이 최대 코사인 유사도 1등 영상을 바로 고른다 (계산이 가벼워 기록하지 않는다)."""
    if reranker is not None and os.path.exists(picks_path):
        samples = pd.read_csv(picks_path, encoding="utf-8-sig")
        samples["top_videos"] = samples.top_videos.str.split("|")
        samples["top_scores"] = samples.top_scores.str.split("|").map(lambda values: [float(v) for v in values])
        return samples
    samples = make_samples(pairs, frames, descriptions)
    samples["top_videos"], samples["top_scores"] = retrieve_top(samples, frames, embeddings, top)
    if reranker is None:
        samples["pick"] = samples.top_videos.str[0]
        return samples
    if dry_run:
        return samples
    samples["pick"] = rerank_picks(samples, descriptions, gt_videos, reranker, alpha)
    samples.assign(top_videos=samples.top_videos.str.join("|"),
                   top_scores=samples.top_scores.map(lambda values: "|".join(f"{v:.6f}" for v in values))
                   ).to_csv(picks_path, index=False, encoding="utf-8-sig")
    return samples


def call_key(cond, query, kind, context_video):
    return f"{cond}|{query}|{kind}|{context_video}"


def make_jobs(samples, gt_videos, descriptions, finished, include_echo=True):
    """생성기 호출 작업. 답은 (질문, 근거 설명)으로만 정해지므로 (조건, 질의 영상, 질문 종류, 근거 영상)마다 한 번만 부른다.
    oracle의 근거는 덮어쓴 지식 영상 설명 = 질의 영상 설명이라 질문마다 1번이고, 근거 영상 자리에 질의 영상을 적는다."""
    jobs = {}
    contexts = [("oracle", row, row.query) for row in samples.drop_duplicates(["query", "qtype"]).itertuples()]
    if include_echo:
        contexts += [("echo", row, row.pick) for row in samples.drop_duplicates(["query", "qtype", "pick"]).itertuples()]
    for cond, row, video in contexts:
        key = call_key(cond, row.query, row.qtype, video)
        text = (descriptions.at[row.query, "place_description"] if cond == "oracle"
                else knowledge_text(row.query, video, descriptions, gt_videos))
        if key not in finished and key not in jobs:
            jobs[key] = {"key": key, "cond": cond, "video": row.query, "qtype": row.qtype, "question": row.question,
                         "gt": row.gt, "context": video, "prompt": build_prompt(text, row.question)}
    return list(jobs.values())


def batch_requests(model, jobs):
    """작업 → (custom_id → 작업, 배치 요청 목록). custom_id는 영문·숫자·_- 64자 이하만 되므로 key 대신 순번을 쓴다."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    job_of_id = {f"job-{i:05d}": job for i, job in enumerate(jobs)}
    requests = [Request(custom_id=custom_id,
                        params=MessageCreateParamsNonStreaming(
                            model=model, max_tokens=BATCH_MAX_TOKENS, system=SYSTEM_PROMPT,
                            messages=[{"role": "user", "content": job["prompt"]}]))
                for custom_id, job in job_of_id.items()]
    return job_of_id, requests


def run_batch_calls(model, jobs, calls_path, finished, state_path):
    """Message Batches API로 작업을 보내고, 끝나면 성공한 결과를 calls_path에 한 줄씩 저장하며 finished에도 넣는다.
    기록 형식은 evaluate_qa.call_model과 같다(채점용 답 원문 raw를 자르지 않고 저장). state_path에 배치 id와 작업을 남겨 두어
    기다리다 중단해도 다시 실행하면 그 배치를 이어서 기다린다."""
    import anthropic
    client = anthropic.Anthropic()
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as file:
            state = json.load(file)
        print(f"진행 중이던 배치 {state['batch_id']}를 이어서 기다린다 (요청 {len(state['jobs'])}건)", flush=True)
    else:
        job_of_id, requests = batch_requests(model, jobs)
        batch = client.messages.batches.create(requests=requests)
        state = {"batch_id": batch.id, "jobs": {custom_id: {k: v for k, v in job.items() if k != "prompt"}
                                                for custom_id, job in job_of_id.items()}}
        with open(state_path, "w", encoding="utf-8") as file:
            json.dump(state, file, ensure_ascii=False)
        print(f"배치 {batch.id} 생성 (요청 {len(requests)}건)", flush=True)

    while True:
        batch = client.messages.batches.retrieve(state["batch_id"])
        if batch.processing_status == "ended":
            break
        counts = batch.request_counts
        print(f"  {time.strftime('%H:%M:%S')} {batch.processing_status}: 처리 중 {counts.processing}, "
              f"성공 {counts.succeeded}, 실패 {counts.errored}", flush=True)
        time.sleep(BATCH_POLL_SECONDS)

    failed = {}
    with open(calls_path, "a", encoding="utf-8") as file:
        for result in client.messages.batches.results(state["batch_id"]):
            record = state["jobs"][result.custom_id]  # 결과는 순서가 섞여 오므로 custom_id로 찾는다
            if result.result.type != "succeeded":
                failed[result.result.type] = failed.get(result.result.type, 0) + 1
                continue
            message = result.result.message
            text = "".join(block.text for block in message.content if block.type == "text")
            record = {**record, "raw": text.strip(), "tok_in": message.usage.input_tokens,
                      "tok_out": message.usage.output_tokens, "batch": True}
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            finished[record["key"]] = record
    os.remove(state_path)
    if failed:
        print(f"실패한 요청 {failed} — 다시 실행하면 이것만 새로 보낸다", flush=True)


def score(results, descriptions):
    """기록의 답(raw)을 현재 csv의 정답으로 채점한다 (evaluate_qa.summarize와 같은 방식)."""
    results = results.copy()
    results["truth"] = [str(descriptions.at[video, f"ground_truth_{kind}"]).strip()
                        for video, kind in zip(results["query"], results.qtype)]
    results["correct"] = singleanswer_exact_match(results.truth.to_numpy(), results.raw.to_numpy())
    results["family"] = np.where(results.qtype.isin(BINARY_TYPES), "binary", "sub")
    return results


def echo_call_key(row):
    return call_key("echo", row.query, row.qtype, row.pick)


def oracle_call_key(row):
    return call_key("oracle", row.query, row.qtype, row.query)


def score_results(samples, gt_videos, finished, descriptions, echo_key=echo_call_key, oracle_key=oracle_call_key):
    """기록의 답을 echo(샘플마다)와 oracle(질의 영상 × 질문 종류마다)에 붙여 채점하고, echo에는 픽 성공(pick_ok)과
    상위 CONTAIN_K개 안 정답 포함(top_ok)을 표시한다. echo_key·oracle_key는 행 → 호출 기록 key (lavis 판은 근거 표기가 다르다)."""
    raw = {key: record["raw"] for key, record in finished.items()}
    echo = samples.assign(raw=[raw[echo_key(row)] for row in samples.itertuples()])
    echo = score(echo, descriptions)
    echo["pick_ok"] = [pick in gt_videos[query] for query, pick in zip(echo["query"], echo.pick)]
    echo["top_ok"] = [bool(set(top[:CONTAIN_K]) & gt_videos[query]) for query, top in zip(echo["query"], echo.top_videos)]
    rows = samples.drop_duplicates(["query", "qtype"])
    oracle = pd.DataFrame({"query": rows["query"].to_numpy(), "qtype": rows.qtype.to_numpy(),
                           "question": rows.question.to_numpy(),
                           "raw": [raw[oracle_key(row)] for row in rows.itertuples()]})
    oracle = score(oracle, descriptions)
    return echo, oracle


def per_video_metrics(echo, oracle):
    """질의 영상별 정확도(binary·sub), 픽 성공률, top-k 포함률 + building."""
    per_video = {}
    for cond, results in (("echo", echo), ("oracle", oracle)):
        for family in ("binary", "sub"):
            per_video[f"Acc({cond},{family})"] = results[results.family == family].groupby("query").correct.mean()
    per_video["픽 성공률"] = echo.groupby("query").pick_ok.mean()
    per_video[f"top{CONTAIN_K} 포함률"] = echo.groupby("query").top_ok.mean()
    per_video = pd.DataFrame(per_video)
    per_video["building"] = per_video.index.map(load_splits().set_index("video_id")["building"])
    return per_video


def building_table(per_video):
    table = per_video.groupby("building").mean()
    table["질의 영상"] = per_video.groupby("building").size()
    table["sub 영상"] = per_video.groupby("building")["Acc(echo,sub)"].count()
    table.loc["all"] = [*per_video.drop(columns="building").mean(), len(per_video), per_video["Acc(echo,sub)"].count()]
    return table


def confusion_matrices(echo, oracle):
    """조건별 binary 혼동행렬 (행=정답, 열=예측)."""
    confusion = {}
    for cond, results in (("echo", echo), ("oracle", oracle)):
        binary = results[results.family == "binary"]
        labels = binary.raw.map(binary_label)
        matrix = pd.DataFrame(0, index=["예", "아니오"], columns=list(ANSWERS))
        for truth in ("예", "아니오"):
            for answer in ANSWERS:
                matrix.loc[truth, answer] = ((binary.truth == truth) & (labels == answer)).sum()
        confusion[cond] = matrix
    return confusion


def summarize(samples, gt_videos, finished, descriptions, echo_key=echo_call_key, oracle_key=oracle_call_key):
    echo, oracle = score_results(samples, gt_videos, finished, descriptions, echo_key, oracle_key)
    return building_table(per_video_metrics(echo, oracle)), confusion_matrices(echo, oracle)


def main():
    check_scoring()
    parser = argparse.ArgumentParser(description="영상 쌍 QA 평가, 예/아니오+주관식 (echo: 상위 영상 재정렬, oracle: 지식 영상)")
    add_embeddings_argument(parser)
    parser.add_argument("--generator", default=DEFAULT_GENERATOR, help="eval/generators.py의 make_generator가 아는 이름")
    parser.add_argument("--reranker", default=DEFAULT_RERANKER,
                        help="eval/reranker.py의 make_reranker가 아는 이름 (seed마다 학습한 재정렬기는 쓸 수 없다)")
    parser.add_argument("--top", type=int, default=TOP_VIDEOS, help="재정렬할 상위 영상 수")
    parser.add_argument("--alpha", type=float, default=VIDEO_WEIGHT,
                        help="영상 유사도 가중치 (재정렬 점수는 1-alpha). 0이면 재정렬 점수만 쓴다")
    parser.add_argument("--no-rerank", action="store_true",
                        help="재정렬기 없이 최대 코사인 유사도 1등 영상을 바로 고른다 (결과 파일 꼬리표 max)")
    parser.add_argument("--dry-run", action="store_true", help="샘플·호출 건수만 세고 끝낸다 (재정렬기·생성기를 부르지 않음)")
    parser.add_argument("--no-batch", action="store_true", help="Message Batches API 대신 바로 부른다 (가격 2배, 빠름)")
    args = parser.parse_args()
    assert 0 <= args.alpha <= 1, "--alpha는 0~1"
    reranker = None if args.no_rerank else make_reranker(args.reranker)
    assert reranker is None or not reranker.uses_seed, "쌍 평가는 seed 분할이 없어서 seed마다 학습한 재정렬기를 쓸 수 없다"
    use_batch = args.generator.startswith("claude-") and not args.no_batch
    rerank_tags = ((f"top{args.top}",) + (() if args.reranker == DEFAULT_RERANKER else (args.reranker,))
                   + (f"a{args.alpha:g}",))
    mode_tags = ("max",) if args.no_rerank else rerank_tags
    picks_path = result_path("qa_pair_picks", args.embeddings, *rerank_tags, "qdesc", PAIRS_TAG, extension="csv")
    # 호출 기록은 재정렬 방식과 상관없이 같이 쓴다: 답은 (질문, 근거 설명)으로만 정해지므로 같은 영상을 고르면 다시 부르지 않는다
    calls_path = result_path("qa_pair_calls", args.embeddings, args.generator, PROMPT_VERSION, "qdesc", PAIRS_TAG,
                             extension="jsonl")
    # 예전 기록: (경로, 그때 덮어쓰기에 쓴 정답 집합). 조합 쌍으로 덮어쓴 기록, 덮어쓰기 전 기록 순
    old_calls = [(result_path("qa_pair_calls", args.embeddings, args.generator, PROMPT_VERSION, "qdesc", extension="jsonl"),
                  combination_gt()),
                 (result_path("qa_pair_calls", args.embeddings, args.generator, PROMPT_VERSION, extension="jsonl"), {})]
    batch_state_path = result_path("qa_pair_batch", args.embeddings, args.generator, PROMPT_VERSION, *mode_tags, "qdesc",
                                   PAIRS_TAG, extension="json")
    summary_path = result_path("qa_pair_summary", args.embeddings, args.generator, PROMPT_VERSION, *mode_tags, "qdesc",
                               PAIRS_TAG, extension="csv")

    pairs, descriptions = load_pairs(), load_descriptions()
    frames, embeddings = load_frames(args.embeddings)
    for video in pairs["query"].unique():
        assert all(truth in ("예", "아니오") for _, _, truth in questions_of(descriptions, video, BINARY_TYPES))
    gt_videos = pairs.groupby("query")["knowledge"].agg(set).to_dict()
    samples = load_or_make_picks(pairs, frames, embeddings, descriptions, gt_videos, args.top, picks_path, args.dry_run,
                                 reranker, args.alpha)
    top_ok = np.mean([bool(set(top[:CONTAIN_K]) & gt_videos[query]) for query, top in zip(samples["query"], samples.top_videos)])
    print(f"질의 영상 {samples['query'].nunique()}개, 샘플 {len(samples)}개(프레임×질문, 종류별 "
          f"{samples.qtype.value_counts().to_dict()}), 상위 {CONTAIN_K}개 안에 지식 영상이 있는 샘플 {top_ok:.3f}")

    finished = load_finished_calls(calls_path)
    for old_path, old_gt in old_calls:
        reused = reuse_calls(old_path, os.devnull if args.dry_run else calls_path, finished, old_gt, gt_videos)
        if reused:
            print(f"예전 기록 {os.path.basename(old_path)}에서 근거 설명이 같은 호출 {reused}건을 가져왔다")
    has_picks = "pick" in samples
    jobs = make_jobs(samples, gt_videos, descriptions, finished, include_echo=has_picks)
    print(f"생성기 호출 {len(jobs)}건 (기록에 이미 있는 호출 {len(finished)}건)", flush=True)
    if args.dry_run:
        if not has_picks:
            distinct = samples.assign(t=samples.top_videos.map(tuple)).drop_duplicates(["question", "t"])
            upper = samples.assign(t=samples.top_videos.map(tuple)).explode("t").drop_duplicates(["query", "qtype", "t"])
            print(f"재정렬 {len(distinct)}건 예정, echo 호출은 재정렬 뒤에 정해짐 (최대 {len(upper)}건)")
        return

    if use_batch and (jobs or os.path.exists(batch_state_path)):
        run_batch_calls(args.generator, jobs, calls_path, finished, batch_state_path)
        left = sum(1 for job in jobs if job["key"] not in finished)
        if left:  # 실패했거나, 이어서 기다린 배치에 없던 작업이 있다 → 요약하면 빠진 답이 생기므로 멈춘다
            print(f"아직 답이 없는 호출 {left}건 — 다시 실행하면 새 배치로 보낸다")
            return
    elif jobs:
        from generators import make_generator
        generator = make_generator(args.generator)
        generator.load()
        run_calls(generator, jobs, calls_path, finished)
    spent = list(finished.values())
    print(f"누적 토큰 입력 {sum(r['tok_in'] for r in spent):,} / 출력 {sum(r['tok_out'] for r in spent):,}")

    table, confusion = summarize(samples, gt_videos, finished, descriptions)
    print(table.round(3).to_string())
    for cond, matrix in confusion.items():
        print(f"\nConfusion Matrix ({cond}, binary, 행=정답·열=예측)\n{matrix.to_string()}")
    table.round(6).to_csv(summary_path, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
