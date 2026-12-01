"""영상 쌍 Retrieval 평가 + 텍스트 재정렬, k-fold판: evaluate_retrieval_qapair_reranker_all.py와 같은 평가(샘플 = 질의 영상 프레임 ×
질문, 상위 5개 영상 재정렬, 덮어쓴 설명 qdesc, any-hit Hit@k·MRR, 재정렬 전 점수도 같이)를 data/pair_splits.csv의 fold마다 test 쌍에만
한다. fold f의 질의 영상·정답·후보에서 뺄 영상은 kfold_common 규칙. 샘플 → 질의 영상 → fold 전체로 평균한 뒤 fold 사이 mean ± std.
재정렬은 모든 fold의 샘플을 한 번에 한다(같은 (질의 영상, 질문, 후보 목록)이면 fold가 달라도 점수를 한 번만 계산).
실행: python eval/evaluate_retrieval_qapair_reranker_kfold.py [--embeddings 이름] [--reranker bge] [--top 5] [--alpha 0.5]
        [--ks 1 2 4] [--qtypes inside outside inside_sub outside_sub]
결과: results/retrieval_qapair_reranker_<임베딩>_<재정렬기>_top<k>_a<alpha>_qdesc_group_kfold.csv (요약),
      results/kfold/<같은 이름>/ (fold별 표·예측·pkl)
"""
import argparse

import pandas as pd

from data_loading import add_embeddings_argument, load_descriptions, load_frames, load_splits
from evaluate_qa import QUESTION_TYPES
from evaluate_qa_pair_all import VIDEO_WEIGHT
from evaluate_retrieval_qapair_all import DEFAULT_KS, PAIRS_TAG
from evaluate_retrieval_qapair_reranker_all import TOP_VIDEOS, make_samples, query_metrics, rerank_top
from kfold_common import (KFOLD_TAG, first_gt_rank, fold_samples, fold_tables, load_folds, mean_std, ranked_videos,
                          rerank_by_fold, report, save_kfold)
from reranker import DEFAULT_RERANKER, make_reranker

SAVED_TOP = 10


def rerank_metrics(folds, samples, ks):
    """fold마다 재정렬 후·전 질의 영상별 지표를 잇는다."""
    metrics = [f"Hit@{k}" for k in ks] + ["MRR"]
    parts = []
    for fold in folds:
        part = samples[samples.fold == fold.fold]
        before = query_metrics(fold.gt, part, "order", ks)
        after = query_metrics(fold.gt, part, "reranked", ks)
        parts.append(after.join(before[metrics + ["mean_rank"]].add_suffix("(재정렬 전)")).assign(fold=fold.fold))
    per_query = pd.concat(parts, ignore_index=True)
    per_query["building"] = per_query["query"].map(load_splits().set_index("video_id")["building"])
    return per_query, metrics + [f"{metric}(재정렬 전)" for metric in metrics]


def fold_predictions(folds, samples, extra_columns=()):
    gt_of = {fold.fold: fold.gt for fold in folds}
    samples = samples.assign(gt_videos=[frozenset(gt_of[f][q]) for f, q in zip(samples.fold, samples["query"])])
    samples["rank"] = [first_gt_rank(order, gt) for order, gt in zip(samples.reranked, samples.gt_videos)]
    samples["rank(재정렬 전)"] = [first_gt_rank(order, gt) for order, gt in zip(samples.order, samples.gt_videos)]
    columns = ["fold", "query", "frame_index", "qtype", "question", "gt_videos", "rank", "rank(재정렬 전)", *extra_columns]
    short, full = {}, {}
    for fold in folds:
        part = samples[samples.fold == fold.fold]
        short[fold.fold] = part[columns].assign(top_videos=part.reranked.str[:SAVED_TOP],
                                                top_videos_before=part.order.str[:SAVED_TOP],
                                                top_scores_before=part.similarity.str[:SAVED_TOP]).reset_index(drop=True)
        full[fold.fold] = {"ranking": part[columns + ["order", "similarity", "reranked"]].reset_index(drop=True)}
    return short, full


def main():
    parser = argparse.ArgumentParser(description="영상 쌍 검색 평가 + 상위 영상 텍스트 재정렬 (한국어), k-fold test 쌍")
    add_embeddings_argument(parser)
    parser.add_argument("--reranker", default=DEFAULT_RERANKER, help="eval/reranker.py의 make_reranker가 아는 이름")
    parser.add_argument("--top", type=int, default=TOP_VIDEOS, help="재정렬할 상위 영상 수")
    parser.add_argument("--alpha", type=float, default=VIDEO_WEIGHT,
                        help="영상 유사도 가중치 (재정렬 점수는 1-alpha). 0이면 재정렬 점수만 쓴다")
    parser.add_argument("--ks", nargs="+", type=int, default=list(DEFAULT_KS), help="Hit@k의 k (영상 개수)")
    parser.add_argument("--qtypes", nargs="+", default=list(QUESTION_TYPES), choices=QUESTION_TYPES, help="재정렬에 쓸 질문 종류")
    args = parser.parse_args()
    assert 0 <= args.alpha <= 1, "--alpha는 0~1"
    reranker = make_reranker(args.reranker)
    assert not reranker.uses_seed, "seed마다 학습한 재정렬기는 쓸 수 없다 (fold별 어댑터는 쓸 수 있다)"

    folds, group_gt = load_folds()
    descriptions = load_descriptions()
    frames, embeddings = load_frames(args.embeddings)
    samples = fold_samples(folds, lambda test: make_samples(test, frames, descriptions, args.qtypes))
    samples["order"], samples["similarity"] = ranked_videos(samples, frames, embeddings)
    # 후보에는 가려진 영상이 없어서 group 정답으로 덮어써도 fold 정답으로 덮어쓴 것과 같다
    samples["reranked"] = rerank_by_fold(reranker, folds, samples,
                                         lambda part: rerank_top(part, descriptions, group_gt, reranker, args.top, args.alpha))

    per_query, columns = rerank_metrics(folds, samples, args.ks)
    counts = {"질의 영상": "query"}
    table = fold_tables(per_query, columns, counts)
    summary = mean_std(table, columns, counts)
    print(f"fold {len(folds)}개, 샘플 {samples.groupby('fold').size().tolist()}, test 질의 영상 {per_query.groupby('fold').size().tolist()}")
    report(summary, columns, f"재정렬기 {args.reranker}, 상위 {args.top}개, alpha {args.alpha:g}, 덮어쓴 설명(qdesc)")

    tags = (args.embeddings, args.reranker, f"top{args.top}", f"a{args.alpha:g}")
    if sorted(args.qtypes) != sorted(QUESTION_TYPES):
        tags += ("-".join(args.qtypes),)
    tags += ("qdesc", PAIRS_TAG, KFOLD_TAG)
    short, full = fold_predictions(folds, samples)
    save_kfold("_".join(("retrieval_qapair_reranker", *tags)), summary, table, folds, short, per_query,
               {"script": "evaluate_retrieval_qapair_reranker_kfold.py", **vars(args)}, columns, extra=full)


if __name__ == "__main__":
    main()
