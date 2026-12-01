"""k-fold 평가(*_kfold.py) 공통: data/pair_splits.csv(make_pair_splits.py)의 fold마다 test 쌍만 평가하고, fold별 결과를 mean ± std로
요약하고, fold별 예측을 csv와 pkl로 저장한다. 평가 방식(샘플, 검색, 재정렬, 프롬프트, 채점, 지표)은 *_all.py 그대로이고 다른 점은 아래뿐이다.
- fold f의 질의 영상 = fold f의 test 쌍에 질의 영상으로 나온 영상. 정답 = 그 질의 영상의 test 쌍 지식 영상들.
- 같은 group 영상인데 fold f에서 train 쌍인 영상(가려진 정답)은 그 질의 영상의 후보(DB)에서 뺀다(filtered 평가). 그래서 후보에
  남은 같은 group 영상은 모두 정답이고, 설명 덮어쓰기(qdesc)·픽 성공·top-k 포함·any-hit 순위가 _all과 같은 규칙으로 정해진다.
  (후보 안에서는 group 정답과 fold 정답이 같으므로, 재정렬·생성기 호출의 근거 텍스트도 _all과 같아 호출 기록을 같이 쓴다.)
요약: fold마다 building별·전체(all) 평균을 내고(_all과 같은 표), fold 사이 평균과 표본 표준편차(ddof=1)를 낸다.
저장: results/<이름>.csv            요약 (지표 열 = fold 평균, '<지표> std' 열 = fold 사이 표준편차)
      results/kfold/<이름>/folds.csv           fold별 building·all 표
      results/kfold/<이름>/fold<n>.csv         fold별 예측 (목록 열은 | 로 이음)
      results/kfold/<이름>/predictions.pkl     설정, 요약, fold별 test 쌍·정답·가려진 영상·예측·질의 영상별 지표 (pandas.read_pickle)
"""
import os
from collections import namedtuple

import numpy as np
import pandas as pd

from data_loading import DATA_DIR, RESULTS_DIR
from evaluate_retrieval_qapair_all import load_pairs, video_max_scores

PAIR_SPLITS_PATH = os.path.join(DATA_DIR, "pair_splits.csv")
KFOLD_TAG = "kfold"

Fold = namedtuple("Fold", ["fold", "test", "gt", "hidden"])  # test 쌍 표, {질의: 정답 set}, {질의: 가려진 영상 set}


def load_folds():
    """pair_splits.csv → ([Fold], group 정답 {질의: 같은 group의 나머지 영상 set})."""
    assert os.path.exists(PAIR_SPLITS_PATH), f"{PAIR_SPLITS_PATH}가 없다. 먼저 python eval/make_pair_splits.py를 실행하세요."
    splits = pd.read_csv(PAIR_SPLITS_PATH, encoding="utf-8-sig")
    pairs = load_pairs()
    assert len(splits) == len(pairs) and \
        set(zip(splits["query"], splits["knowledge"])) == set(zip(pairs["query"], pairs["knowledge"])), \
        "pair_splits.csv의 쌍이 지금 video_pairs.xlsx와 다르다. python eval/make_pair_splits.py를 다시 실행하세요."
    group_gt = pairs.groupby("query")["knowledge"].agg(set).to_dict()
    numbers = sorted(int(column[4:]) for column in splits.columns if column.startswith("fold") and column[4:].isdigit())
    folds = []
    for number in numbers:
        test = splits.loc[splits[f"fold{number}"] == "test", ["group", "building", "query", "knowledge"]]
        test = test.reset_index(drop=True)
        gt = test.groupby("query")["knowledge"].agg(set).to_dict()
        folds.append(Fold(number, test, gt, {query: group_gt[query] - videos for query, videos in gt.items()}))
    assert sum(len(fold.test) for fold in folds) == len(pairs), "모든 쌍이 정확히 한 fold에서 test여야 한다"
    return folds, group_gt


def fold_samples(folds, make):
    """fold마다 make(test 쌍 표)로 샘플을 만들어 fold 열과 후보에서 뺄 영상 열(exclude = 자기 영상 + 가려진 영상)을 붙여 잇는다."""
    parts = []
    for fold in folds:
        samples = make(fold.test)
        samples.insert(0, "fold", fold.fold)
        samples["exclude"] = samples["query"].map(lambda query: frozenset(fold.hidden[query] | {query}))
        parts.append(samples)
    return pd.concat(parts, ignore_index=True)


def rerank_by_fold(reranker, folds, samples, run):
    """run(샘플 표) -> 샘플마다 값 목록. fold마다 학습한 재정렬기(uses_fold)면 fold마다 그 fold의 어댑터로 그 fold 샘플만 돌리고,
    아니면 모든 fold를 한 번에 돌린다. 샘플 순서대로 값 목록을 돌려준다."""
    if not getattr(reranker, "uses_fold", False):
        return run(samples)
    values = {}
    for fold in folds:
        part = samples[samples.fold == fold.fold]
        reranker.fold = fold.fold
        values.update(zip(part.index, run(part)))
    return [values[index] for index in samples.index]


def ranked_videos(samples, frames, embeddings, top=None):
    """샘플마다 exclude를 뺀 영상의 순서와 최대 코사인 유사도 (내림차순, 동점은 영상 이름순 = _all과 같은 정렬). top이 있으면 상위 top개만.
    영상 점수는 프레임마다 한 번만 계산한다. embeddings가 {fold: 행렬}(fold별 학습 임베딩)이면 샘플의 fold 행렬을 쓴다."""
    frame_video = frames.video_id.to_numpy()
    videos = np.array(sorted(set(frame_video)))
    of_frame = {}
    orders, similarities = [], []
    for fold, frame_index, exclude in zip(samples.fold, samples.frame_index, samples.exclude):
        key = (fold, frame_index) if isinstance(embeddings, dict) else frame_index
        if key not in of_frame:
            matrix = embeddings[fold] if isinstance(embeddings, dict) else embeddings
            scores = video_max_scores(matrix[[frame_index]] @ matrix.T, frame_video, videos)[0]
            order = np.argsort(-scores, kind="stable")
            of_frame[key] = (list(videos[order]), [float(scores[i]) for i in order])
        order, scores = of_frame[key]
        keep = [i for i, video in enumerate(order) if video not in exclude][:top]
        orders.append([order[i] for i in keep])
        similarities.append([scores[i] for i in keep])
    return orders, similarities


def first_gt_rank(order, gt):
    """순서 목록에서 가장 앞선 정답의 순위(1부터)."""
    return min(order.index(video) for video in gt) + 1


def fold_tables(per_query, metrics, counts, extra=None):
    """per_query: fold·building·지표 열이 있는 질의 영상별 표. fold마다 _all과 같은 building별·all 평균 표를 만들어
    (행, fold) 인덱스로 잇는다. counts: {열 이름: 개수를 셀 per_query 열}. extra: {행 이름: fold·지표 열이 있는 표}(예: random)."""
    tables = []
    for fold, part in per_query.groupby("fold"):
        table = part.groupby("building")[metrics].mean()
        table.loc["all"] = part[metrics].mean()
        for name, column in counts.items():
            table[name] = [*part.groupby("building")[column].count().reindex(table.index[:-1]), part[column].count()]
        for name, rows in (extra or {}).items():
            table.loc[name] = [*rows.loc[rows.fold == fold, metrics].mean(), *[np.nan] * len(counts)]
        table.index.name = "row"
        tables.append(table.assign(fold=fold).set_index("fold", append=True))
    return pd.concat(tables)


def mean_std(table, metrics, counts):
    """fold별 표 → 행마다 fold 평균, '<지표> std'(fold 사이 표본 표준편차), 개수 열은 fold 평균, 'fold 수'."""
    grouped = table.groupby(level="row", sort=False)
    mean, std = grouped[metrics].mean(), grouped[metrics].std(ddof=1)
    summary = pd.DataFrame(index=mean.index)
    for metric in metrics:
        summary[metric] = mean[metric]
        summary[f"{metric} std"] = std[metric]
    for name in counts:
        summary[f"{name}(fold 평균)"] = grouped[name].mean()
    summary["fold 수"] = grouped[metrics[0]].count()
    buildings = sorted(row for row in summary.index if row not in ("all", "random"))
    return summary.reindex(buildings + [row for row in ("all", "random") if row in summary.index])


def format_mean_std(summary, metrics, digits=3):
    """출력용: 지표마다 'mean ± std' 문자열, 나머지 열은 그대로."""
    shown = pd.DataFrame(index=summary.index)
    for metric in metrics:
        shown[metric] = [f"{m:.{digits}f} ± {s:.{digits}f}" if pd.notna(s) else (f"{m:.{digits}f}" if pd.notna(m) else "-")
                         for m, s in zip(summary[metric], summary[f"{metric} std"])]
    for column in summary.columns:
        if column not in metrics and not column.endswith(" std"):
            shown[column] = summary[column].round(1)
    return shown


def output_paths(name):
    """name: 확장자 없는 결과 이름 → (요약 csv 경로, 자세한 결과 폴더)."""
    detail_dir = os.path.join(RESULTS_DIR, KFOLD_TAG, name)
    os.makedirs(detail_dir, exist_ok=True)
    return os.path.join(RESULTS_DIR, name + ".csv"), detail_dir


def flatten_lists(frame):
    """csv 저장용: 목록·집합 열은 | 로 잇는다 (집합은 정렬)."""
    frame = frame.copy()
    for column in frame.columns:
        sample = frame[column].dropna().iloc[0] if frame[column].notna().any() else None
        if isinstance(sample, (list, tuple)):
            frame[column] = frame[column].map(lambda values: "|".join(str(value) for value in values), na_action="ignore")
        elif isinstance(sample, (set, frozenset)):
            frame[column] = frame[column].map(lambda values: "|".join(sorted(str(value) for value in values)), na_action="ignore")
    return frame


def save_kfold(name, summary, table, folds, predictions, per_query, config, metrics, extra=None):
    """요약·fold별 표·fold별 예측(csv)·전체(pkl) 저장. predictions: {fold 번호: 예측 표}, per_query: fold 열이 있는 질의 영상별 표,
    extra: pkl의 fold마다 더 넣을 것 {fold 번호: dict} (예: QA의 oracle 결과, 혼동행렬)."""
    summary_path, detail_dir = output_paths(name)
    summary.round(6).to_csv(summary_path, encoding="utf-8-sig")
    table.round(6).to_csv(os.path.join(detail_dir, "folds.csv"), encoding="utf-8-sig")
    for fold, frame in predictions.items():
        flatten_lists(frame).to_csv(os.path.join(detail_dir, f"fold{fold}.csv"), index=False, encoding="utf-8-sig")
    payload = {
        "config": config,
        "metrics": metrics,
        "summary": summary,
        "fold_table": table,
        "folds": {fold.fold: {"test_pairs": fold.test, "gt_videos": fold.gt, "hidden_videos": fold.hidden,
                              "predictions": predictions[fold.fold],
                              "per_query": per_query[per_query.fold == fold.fold].reset_index(drop=True),
                              **(extra or {}).get(fold.fold, {})}
                  for fold in folds},
    }
    pd.to_pickle(payload, os.path.join(detail_dir, "predictions.pkl"))
    print(f"저장: {summary_path}\n      {detail_dir} (folds.csv, fold<n>.csv, predictions.pkl)")


def report(summary, metrics, title):
    print(f"{title} — fold {int(summary['fold 수'].max())}개의 mean ± std (std는 fold 사이 표본 표준편차)")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(format_mean_std(summary, metrics).to_string())
