"""영상 쌍 Retrieval 평가, k-fold판: evaluate_retrieval_qapair_all.py와 같은 평가를 data/pair_splits.csv의 fold마다 test 쌍에만 한다.
fold f: 질의 영상 = test 쌍의 질의 영상, 정답 = 그 test 쌍의 지식 영상들, 같은 group인데 fold f에서 train 쌍인 영상은 후보에서 뺀다
(kfold_common 참고). 질의 영상의 프레임마다 후보 영상을 '그 영상 프레임들과의 최대 코사인 유사도'로 정렬하고 any-hit 순위
(정답이 아닌 후보 중 가장 높은 정답보다 점수가 높은 수 + 1, 동점은 정답에 유리하게)로 Hit@k·MRR을 구해 프레임 → 질의 영상 →
fold 전체 순으로 평균한 뒤 fold 사이 mean ± std를 낸다. random 행은 질의 영상마다 후보 수·정답 수로 계산한 무작위 기댓값이다.
실행: python eval/evaluate_retrieval_qapair_kfold.py [--embeddings 이름] [--ks 1 2 4]
결과: results/retrieval_qapair_<이름>_group_kfold.csv (요약), results/kfold/retrieval_qapair_<이름>_group_kfold/ (fold별 표·예측·pkl)
"""
import argparse

import numpy as np
import pandas as pd

from data_loading import add_embeddings_argument, load_frames, load_splits
from evaluate_retrieval_qapair_all import DEFAULT_KS, PAIRS_TAG, random_metrics, rank_metrics
from kfold_common import (KFOLD_TAG, fold_samples, fold_tables, load_folds, mean_std, ranked_videos, report, save_kfold)

SAVED_TOP = 10  # fold별 예측 csv에 남길 상위 영상 수 (pkl에는 전체 순서)


def frame_samples(frames):
    def make(test):
        rows = [{"query": query, "frame_index": frame_index, "frame": int(frames.frame_idx.iloc[frame_index])}
                for query in sorted(test["query"].unique())
                for frame_index in np.where(frames.video_id.to_numpy() == query)[0]]
        return pd.DataFrame(rows)
    return make


def any_hit_rank(order, similarities, gt):
    """정답이 아닌 후보 중 가장 높은 정답보다 점수가 높은 수 + 1 (동점은 정답에 유리, _all의 any_hit_ranks와 같음)."""
    best = max(score for video, score in zip(order, similarities) if video in gt)
    return sum(score > best for video, score in zip(order, similarities) if video not in gt) + 1


def main():
    parser = argparse.ArgumentParser(description="영상 쌍 검색 평가, k-fold test 쌍 (any-hit)")
    add_embeddings_argument(parser)
    parser.add_argument("--ks", nargs="+", type=int, default=list(DEFAULT_KS), help="Hit@k의 k (영상 개수)")
    args = parser.parse_args()

    folds, _ = load_folds()
    frames, embeddings = load_frames(args.embeddings)
    samples = fold_samples(folds, frame_samples(frames))
    samples["order"], samples["similarity"] = ranked_videos(samples, frames, embeddings)
    gt_of = {fold.fold: fold.gt for fold in folds}
    samples["gt_videos"] = [frozenset(gt_of[fold][query]) for fold, query in zip(samples.fold, samples["query"])]
    samples["rank"] = [any_hit_rank(order, similarity, gt) for order, similarity, gt
                       in zip(samples.order, samples.similarity, samples.gt_videos)]
    samples["candidates"] = samples.order.map(len)

    metrics = [f"Hit@{k}" for k in args.ks] + ["MRR"]
    building_of = load_splits().set_index("video_id")["building"]
    rows, random_rows = [], []
    for (fold, query), group in samples.groupby(["fold", "query"]):
        gt = gt_of[fold][query]
        rows.append({"fold": fold, "query": query, "knowledge": ";".join(sorted(gt)), "gt_videos": len(gt),
                     "candidates": group.candidates.iloc[0], "frames": len(group), **rank_metrics(group["rank"].to_numpy(), args.ks)})
        random_rows.append({"fold": fold, **random_metrics(len(gt), group.candidates.iloc[0], args.ks)})
    per_query = pd.DataFrame(rows)
    per_query["building"] = per_query["query"].map(building_of)
    counts = {"질의 영상": "query"}
    table = fold_tables(per_query, metrics, counts, extra={"random": pd.DataFrame(random_rows)})
    summary = mean_std(table, metrics, counts)
    print(f"fold {len(folds)}개, test 쌍 {[len(fold.test) for fold in folds]}, "
          f"test 질의 영상 {per_query.groupby('fold').size().tolist()}, any-hit(첫 정답 순위), 가려진 같은 group 영상은 후보에서 뺌")
    report(summary, metrics, f"retrieval {args.embeddings}")

    columns = ["fold", "query", "frame_index", "frame", "gt_videos", "rank", "candidates"]
    predictions = {}
    for fold in folds:
        part = samples[samples.fold == fold.fold]
        predictions[fold.fold] = part[columns].assign(top_videos=part.order.str[:SAVED_TOP],
                                                      top_scores=part.similarity.str[:SAVED_TOP]).reset_index(drop=True)
    full = {fold.fold: samples.loc[samples.fold == fold.fold, columns + ["order", "similarity"]].reset_index(drop=True)
            for fold in folds}
    save_kfold("_".join(("retrieval_qapair", args.embeddings, PAIRS_TAG, KFOLD_TAG)), summary, table, folds, predictions,
               per_query, {"script": "evaluate_retrieval_qapair_kfold.py", **vars(args)}, metrics,
               extra={fold: {"ranking": frame} for fold, frame in full.items()})


if __name__ == "__main__":
    main()
