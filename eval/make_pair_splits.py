"""영상 쌍(pair sample) train/test 교차 분할 - 질의 영상 단위. val은 만들지 않는다.
video_pairs.xlsx의 pairs 시트(같은 group 안 영상 순열, HEIC 제외 282쌍)를 다음처럼 나눈다.
1) 영상마다 test fold를 하나 정한다. 그 영상이 질의인 쌍(A→B, A→C, ...)이 전부 그 fold의 test가 된다.
   모든 영상이 정확히 한 fold에서 test 질의이므로 모든 쌍도 정확히 한 fold에서만 test다.
2) 같은 group 영상은 서로 다른 fold에 넣는다(group 영상 수 ≤ FOLDS여야 한다). 그래서 한 fold의 test 질의는 group마다 최대 1개.
3) fold별 test 쌍 수를 고르게: 영상이 많은 group부터, 지금까지 test 쌍이 가장 적은 fold들에 group 영상을 하나씩 넣는다
   (어느 영상이 어느 fold에 갈지는 seed로 섞는다). 영상 2개인 group도 test에 들어간다.
학습 쪽 규칙 (finetune_reranker_pair.py): fold f의 test 질의 영상은 질의로도, 지식(positive)으로도, hard negative로도 학습에
쓰지 않는다. 같은 group의 나머지 영상끼리의 쌍은 학습에 남는다 (같은 장소를 다른 시점에서 알아보는 것이 학습 목표).
평가 쪽 (kfold_common): test 질의의 쌍이 모두 같은 fold라서 가려진 정답(hidden)은 없고, 후보에서 빼는 영상은 자기 영상뿐이다.
입력: video_pairs.xlsx   결과: data/pair_splits.csv (group, building, query, knowledge, test_fold, fold1..foldN = train|test)
기존 data/splits.csv(영상 단위 seed 분할, building 조회에도 쓰임)는 건드리지 않는다.
실행: python eval/make_pair_splits.py [--folds 6] [--seed 0]
"""
import argparse
import os

import numpy as np
import pandas as pd

from data_loading import DATA_DIR
from evaluate_retrieval_qapair_all import PAIRS_PATH, load_groups, load_pairs

FOLDS = 6
SEED = 0
SPLITS_PATH = os.path.join(DATA_DIR, "pair_splits.csv")


def assign_query_folds(pairs, folds, rng):
    """질의 영상 → test fold 번호(1..folds). group 영상은 서로 다른 fold, fold별 test 쌍 수(영상마다 group 크기 - 1)는 고르게."""
    videos = pairs.groupby("group")["query"].unique()
    assert videos.map(len).max() <= folds, f"영상이 {folds}개보다 많은 group이 있다: {videos.map(len).max()}개"
    load, fold_of = [0] * folds, {}
    for group in sorted(videos.index, key=lambda group: (-len(videos[group]), group)):
        members = sorted(videos[group])
        chosen = sorted(range(folds), key=lambda fold: (load[fold], fold))[:len(members)]
        for video, fold in zip(rng.permutation(members), chosen):
            fold_of[video] = fold + 1
            load[fold] += len(members) - 1
    return fold_of


def main():
    parser = argparse.ArgumentParser(description="영상 쌍 train/test 교차 분할 (질의 영상 단위)")
    parser.add_argument("--folds", type=int, default=FOLDS, help="fold 수 (group 최대 영상 수 이상)")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    pairs = load_pairs()
    group_of = {video: group for group, ids in load_groups().items() for video in ids}
    pairs.insert(0, "group", pairs["query"].map(group_of))
    assert (pairs.group == pairs["knowledge"].map(group_of)).all(), "질의 영상과 지식 영상의 group이 다르다"
    building_of = pd.read_excel(PAIRS_PATH, sheet_name="groups").set_index("group")["building"]
    pairs.insert(1, "building", pairs.group.map(building_of))

    fold_of = assign_query_folds(pairs, args.folds, np.random.default_rng(args.seed))
    pairs["test_fold"] = pairs["query"].map(fold_of)
    assert sorted(pairs.test_fold.unique()) == list(range(1, args.folds + 1))
    assert (pairs.groupby(["group", "test_fold"])["query"].nunique() == 1).all(), "한 fold에 같은 group의 test 질의가 2개"
    for fold in range(1, args.folds + 1):
        pairs[f"fold{fold}"] = np.where(pairs.test_fold == fold, "test", "train")

    pairs = pairs.sort_values(["group", "query", "knowledge"]).reset_index(drop=True)
    pairs.to_csv(SPLITS_PATH, index=False, encoding="utf-8-sig")

    rows = []
    for fold in range(1, args.folds + 1):
        test_queries = set(pairs["query"][pairs.test_fold == fold])
        train = pairs[(pairs.test_fold != fold) & ~pairs["knowledge"].isin(test_queries)]
        rows.append({"fold": fold, "test 질의 영상": len(test_queries), "test 쌍": (pairs.test_fold == fold).sum(),
                     "test group 수": pairs.group[pairs.test_fold == fold].nunique(),
                     "학습 쌍(test 질의 제외)": len(train),
                     "그중 test group 안": train.group.isin(set(pairs.group[pairs.test_fold == fold])).sum()})
    print(f"쌍 {len(pairs)}개, 질의 영상 {pairs['query'].nunique()}개, group {pairs.group.nunique()}개 → fold {args.folds}개")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"저장: {SPLITS_PATH}")


if __name__ == "__main__":
    main()
