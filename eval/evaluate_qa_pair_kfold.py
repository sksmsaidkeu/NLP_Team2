"""영상 쌍 QA 평가, k-fold판: evaluate_qa_pair_all.py와 같은 평가(샘플 = 질의 영상 프레임 × 질문 4종, echo: 상위 5개 영상 재정렬 후
1개를 골라 그 설명으로 답, oracle: 덮어쓴 지식 영상 설명 = 질의 영상 설명으로 답, 채점·지표 동일)를 data/pair_splits.csv의 fold마다
test 쌍에만 한다. fold f의 질의 영상·정답·후보에서 뺄 영상은 kfold_common 규칙(같은 group인데 train 쌍인 영상은 후보에서 뺀다).
샘플 → 질의 영상 → fold 전체로 평균한 뒤 fold 사이 mean ± std를 낸다.
재정렬은 모든 fold의 샘플을 한 번에 한다(fold별 어댑터 bge-ft-lrpair*면 fold마다 그 fold 어댑터로, kfold_common.rerank_by_fold). 생성기 호출 기록은 evaluate_qa_pair_all.py와 같은 파일을 같이 쓴다: 후보에 가려진 영상이 없어서
같은 (조건, 질의 영상, 질문 종류, 근거 영상)이면 근거 텍스트가 _all과 같기 때문이다. 그래서 _all을 먼저 돌렸으면 새로 고른 영상만 새로 부른다.
실행: python eval/evaluate_qa_pair_kfold.py [--embeddings 이름] [--generator 이름] [--reranker 이름] [--top 5] [--alpha 0.5]
        [--no-rerank] [--dry-run] [--no-batch]
기록: results/qa_pair_picks_<임베딩>_top<k>[_재정렬기]_a<alpha>_qdesc_group_kfold.csv (재정렬 결과, 있으면 재사용),
      results/qa_pair_calls_<임베딩>_<생성기>_spec_qdesc_group.jsonl (_all과 공유),
      results/qa_pair_summary_<임베딩>_<생성기>_spec_<top<k>[_재정렬기]_a<alpha> | max>_qdesc_group_kfold.csv (요약),
      results/kfold/<요약과 같은 이름>/ (fold별 표·예측·pkl: echo·oracle 답과 채점, 혼동행렬)
"""
import argparse
import os

import numpy as np
import pandas as pd

from data_loading import DEFAULT_GENERATOR, add_embeddings_argument, load_descriptions, load_frames, result_path
from evaluate_qa import BINARY_TYPES, PROMPT_VERSION, check_scoring, load_finished_calls, questions_of, run_calls
from evaluate_qa_pair_all import (CONTAIN_K, TOP_VIDEOS, VIDEO_WEIGHT, confusion_matrices, echo_call_key, make_jobs,
                                  make_samples, oracle_call_key, per_video_metrics, rerank_picks, reuse_calls,
                                  run_batch_calls, score_results)
from evaluate_retrieval_qapair_all import PAIRS_TAG, combination_gt
from kfold_common import (KFOLD_TAG, flatten_lists, fold_samples, fold_tables, load_folds, mean_std, ranked_videos,
                          rerank_by_fold, report, save_kfold)
from reranker import DEFAULT_RERANKER, make_reranker

QA_METRICS = ["Acc(echo,binary)", "Acc(echo,sub)", "Acc(oracle,binary)", "Acc(oracle,sub)", "픽 성공률", f"top{CONTAIN_K} 포함률"]
QA_COUNTS = {"질의 영상": "query", "sub 영상": "Acc(echo,sub)"}
SAMPLE_KEYS = ["fold", "query", "frame_index", "qtype"]


def load_saved_picks(samples, picks_path, columns):
    """저장된 재정렬 결과가 지금 샘플(순서·상위 영상)과 같으면 columns를 붙여 돌려준다."""
    saved = pd.read_csv(picks_path, encoding="utf-8-sig")
    same = (len(saved) == len(samples)
            and (saved[SAMPLE_KEYS].astype(str).to_numpy() == samples[SAMPLE_KEYS].astype(str).to_numpy()).all()
            and (saved.top_videos.to_numpy() == samples.top_videos.str.join("|").to_numpy()).all())
    assert same, f"{picks_path}가 지금 샘플과 다르다 (pair_splits.csv나 임베딩이 바뀜). 지우고 다시 실행하세요."
    return samples.assign(**{column: saved[column].to_numpy() for column in columns})


def save_picks(samples, picks_path):
    flatten_lists(samples.drop(columns="exclude")).to_csv(picks_path, index=False, encoding="utf-8-sig")


def call_generator(generator_name, jobs, calls_path, finished, batch_state_path, use_batch):
    """_all과 같은 호출 흐름. 아직 답이 없는 호출이 남으면 False."""
    if use_batch and (jobs or os.path.exists(batch_state_path)):
        run_batch_calls(generator_name, jobs, calls_path, finished, batch_state_path)
        left = sum(1 for job in jobs if job["key"] not in finished)
        if left:
            print(f"아직 답이 없는 호출 {left}건 — 다시 실행하면 새 배치로 보낸다")
            return False
    elif jobs:
        from generators import make_generator
        generator = make_generator(generator_name)
        generator.load()
        run_calls(generator, jobs, calls_path, finished)
    spent = list(finished.values())
    print(f"누적 토큰 입력 {sum(r['tok_in'] for r in spent):,} / 출력 {sum(r['tok_out'] for r in spent):,}")
    return True


def fold_results(folds, samples, finished, descriptions, echo_key=echo_call_key, oracle_key=oracle_call_key):
    """fold마다 fold 정답으로 채점 → (질의 영상별 지표 표, fold별 예측 {fold: 표}, pkl용 {fold: echo·oracle·혼동행렬}, 혼동행렬 합)."""
    per_query, predictions, extra, total = [], {}, {}, None
    for fold in folds:
        part = samples[samples.fold == fold.fold].drop(columns="exclude")
        echo, oracle = score_results(part, fold.gt, finished, descriptions, echo_key, oracle_key)
        echo.insert(echo.columns.get_loc("query") + 1, "gt_videos", echo["query"].map(lambda q: frozenset(fold.gt[q])))
        oracle.insert(0, "fold", fold.fold)
        per_video = per_video_metrics(echo, oracle)
        per_video.index.name = "query"
        per_query.append(per_video.reset_index().assign(fold=fold.fold))
        confusion = confusion_matrices(echo, oracle)
        total = confusion if total is None else {cond: total[cond] + matrix for cond, matrix in confusion.items()}
        predictions[fold.fold] = pd.concat([echo.assign(cond="echo"), oracle.assign(cond="oracle")], ignore_index=True)
        extra[fold.fold] = {"echo": echo.reset_index(drop=True), "oracle": oracle, "confusion": confusion}
    return pd.concat(per_query, ignore_index=True), predictions, extra, total


def summarize_and_save(folds, per_query, predictions, extra, confusion, name, title, config):
    table = fold_tables(per_query, QA_METRICS, QA_COUNTS)
    summary = mean_std(table, QA_METRICS, QA_COUNTS)
    report(summary, QA_METRICS, title)
    for cond, matrix in confusion.items():
        print(f"\nConfusion Matrix ({cond}, binary, 모든 fold 합, 행=정답·열=예측)\n{matrix.to_string()}")
    save_kfold(name, summary, table, folds, predictions, per_query, config, QA_METRICS, extra=extra)


def main():
    check_scoring()
    parser = argparse.ArgumentParser(description="영상 쌍 QA 평가 (echo: 상위 영상 재정렬, oracle: 지식 영상), k-fold test 쌍")
    add_embeddings_argument(parser)
    parser.add_argument("--generator", default=DEFAULT_GENERATOR, help="eval/generators.py의 make_generator가 아는 이름")
    parser.add_argument("--reranker", default=DEFAULT_RERANKER, help="eval/reranker.py의 make_reranker가 아는 이름")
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
    assert reranker is None or not reranker.uses_seed, "seed마다 학습한 재정렬기는 쓸 수 없다 (fold별 어댑터는 쓸 수 있다)"
    use_batch = args.generator.startswith("claude-") and not args.no_batch
    rerank_tags = ((f"top{args.top}",) + (() if args.reranker == DEFAULT_RERANKER else (args.reranker,))
                   + (f"a{args.alpha:g}",))
    mode_tags = ("max",) if args.no_rerank else rerank_tags
    picks_path = result_path("qa_pair_picks", args.embeddings, *rerank_tags, "qdesc", PAIRS_TAG, KFOLD_TAG, extension="csv")
    calls_path = result_path("qa_pair_calls", args.embeddings, args.generator, PROMPT_VERSION, "qdesc", PAIRS_TAG,
                             extension="jsonl")  # evaluate_qa_pair_all.py와 공유
    old_calls = [(result_path("qa_pair_calls", args.embeddings, args.generator, PROMPT_VERSION, "qdesc", extension="jsonl"),
                  combination_gt()),
                 (result_path("qa_pair_calls", args.embeddings, args.generator, PROMPT_VERSION, extension="jsonl"), {})]
    batch_state_path = result_path("qa_pair_batch", args.embeddings, args.generator, PROMPT_VERSION, *mode_tags, "qdesc",
                                   PAIRS_TAG, KFOLD_TAG, extension="json")
    name = "_".join(("qa_pair_summary", args.embeddings, args.generator, PROMPT_VERSION, *mode_tags, "qdesc", PAIRS_TAG,
                     KFOLD_TAG))

    folds, group_gt = load_folds()
    descriptions = load_descriptions()
    frames, embeddings = load_frames(args.embeddings)
    for video in group_gt:
        assert all(truth in ("예", "아니오") for _, _, truth in questions_of(descriptions, video, BINARY_TYPES))
    samples = fold_samples(folds, lambda test: make_samples(test, frames, descriptions))
    samples["top_videos"], samples["top_scores"] = ranked_videos(samples, frames, embeddings, top=args.top)
    if reranker is None:
        samples["pick"] = samples.top_videos.str[0]
    elif os.path.exists(picks_path):
        samples = load_saved_picks(samples, picks_path, ["pick"])
    elif not args.dry_run:
        # 후보에는 가려진 영상이 없어서 group 정답으로 덮어써도 fold 정답으로 덮어쓴 것과 같다
        samples["pick"] = rerank_by_fold(reranker, folds, samples,
                                         lambda part: rerank_picks(part, descriptions, group_gt, reranker, args.alpha))
        save_picks(samples, picks_path)
    top_ok = np.mean([bool(set(top[:CONTAIN_K]) & group_gt[query]) for query, top in zip(samples["query"], samples.top_videos)])
    print(f"fold {len(folds)}개, 샘플 {samples.groupby('fold').size().tolist()}, test 질의 영상 "
          f"{samples.groupby('fold')['query'].nunique().tolist()}, 상위 {CONTAIN_K}개 안에 정답이 있는 샘플 {top_ok:.3f}")

    finished = load_finished_calls(calls_path)
    for old_path, old_gt in old_calls:
        reused = reuse_calls(old_path, os.devnull if args.dry_run else calls_path, finished, old_gt, group_gt)
        if reused:
            print(f"예전 기록 {os.path.basename(old_path)}에서 근거 설명이 같은 호출 {reused}건을 가져왔다")
    has_picks = "pick" in samples
    jobs = make_jobs(samples, group_gt, descriptions, finished, include_echo=has_picks)
    print(f"생성기 호출 {len(jobs)}건 (기록에 이미 있는 호출 {len(finished)}건)", flush=True)
    if args.dry_run:
        if not has_picks:
            upper = samples.assign(t=samples.top_videos.map(tuple)).explode("t").drop_duplicates(["query", "qtype", "t"])
            upper = sum(call_key not in finished for call_key in
                        (f"echo|{q}|{k}|{v}" for q, k, v in zip(upper["query"], upper.qtype, upper.t)))
            print(f"echo 호출은 재정렬 뒤에 정해짐 (기록에 없는 후보 기준 최대 {upper}건)")
        return
    if not call_generator(args.generator, jobs, calls_path, finished, batch_state_path, use_batch):
        return

    per_query, predictions, extra, confusion = fold_results(folds, samples, finished, descriptions)
    title = f"QA {args.embeddings} " + ("재정렬 없음(max)" if args.no_rerank else f"재정렬기 {args.reranker}, alpha {args.alpha:g}")
    summarize_and_save(folds, per_query, predictions, extra, confusion, name, title,
                       {"script": "evaluate_qa_pair_kfold.py", **vars(args)})


if __name__ == "__main__":
    main()
