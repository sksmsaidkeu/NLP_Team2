"""영상 쌍(pair sample) train/test 교차 분할. val은 만들지 않는다.
video_pairs.xlsx의 pairs 시트(같은 group 안 영상 순열, HEIC 제외 282쌍)를 다음처럼 나눈다.
1) group 40개를 GROUPS_PER_SET개씩 묶는다(쌍 수 합이 비슷하도록 큰 group부터 쌍 합이 가장 작은 묶음에 배정).
2) 한 묶음을 고르면 그 묶음의 group마다 쌍을 섞어 PARTS등분하고, 그중 한 몫을 test, 나머지 몫과 다른 묶음의 group 전부를 train으로 쓴다.
3) 몫을 바꿔 가며 PARTS번, 묶음마다 반복한다 → fold 수 = 묶음 수 × PARTS. 모든 쌍은 정확히 한 fold에서만 test다.
같은 group의 역방향 쌍(a→b, b→a)이 train/test에 갈라질 수 있다(누수 허용).
입력: video_pairs.xlsx   결과: data/pair_splits.csv (group, building, query, knowledge, set, test_fold, fold1..foldN = train|test)
기존 data/splits.csv(영상 단위 seed 분할, building 조회에도 쓰임)는 건드리지 않는다.
실행: python eval/make_pair_splits.py [--groups-per-set 20] [--parts 3] [--seed 0]
"""
import argparse
import os

import numpy as np
import pandas as pd

from data_loading import DATA_DIR
from evaluate_retrieval_qapair_all import PAIRS_PATH, load_groups, load_pairs

GROUPS_PER_SET = 20
PARTS = 3
SEED = 0
SPLITS_PATH = os.path.join(DATA_DIR, "pair_splits.csv")


def make_sets(pair_count, groups_per_set):
    """group → 쌍 수. 쌍 수가 큰 group부터, 아직 덜 찬 묶음 중 쌍 합이 가장 작은 묶음에 넣는다."""
    assert len(pair_count) % groups_per_set == 0, f"group {len(pair_count)}개를 {groups_per_set}개씩 나눌 수 없다"
    sets = [[] for _ in range(len(pair_count) // groups_per_set)]
    for group in sorted(pair_count, key=lambda group: (-pair_count[group], group)):
        open_sets = [s for s in sets if len(s) < groups_per_set]
        min(open_sets, key=lambda s: sum(pair_count[g] for g in s)).append(group)
    return sets


def assign_parts(pairs, groups, parts, rng):
    """묶음 안 group마다 쌍을 섞어 parts등분한다. 큰 몫부터 지금까지 쌍이 가장 적은 몫에 넣어 몫 크기를 고르게 맞춘다.
    돌려주는 값: 쌍 index → 몫 번호(0..parts-1)."""
    part_of, part_size = {}, [0] * parts
    for group in sorted(groups, key=lambda group: (-(pairs.group == group).sum(), group)):
        index = rng.permutation(pairs.index[pairs.group == group].to_numpy())
        chunks = sorted(np.array_split(index, parts), key=len, reverse=True)
        for chunk, part in zip(chunks, sorted(range(parts), key=lambda part: part_size[part])):
            part_of.update(dict.fromkeys(chunk, part))
            part_size[part] += len(chunk)
    return part_of


def main():
    parser = argparse.ArgumentParser(description="영상 쌍 train/test 교차 분할")
    parser.add_argument("--groups-per-set", type=int, default=GROUPS_PER_SET, help="한 번에 고르는 group 수")
    parser.add_argument("--parts", type=int, default=PARTS, help="고른 group 안의 쌍을 몇 등분할지 (한 몫이 test)")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    pairs = load_pairs()
    group_of = {video: group for group, ids in load_groups().items() for video in ids}
    pairs.insert(0, "group", pairs["query"].map(group_of))
    assert (pairs.group == pairs["knowledge"].map(group_of)).all(), "질의 영상과 지식 영상의 group이 다르다"
    building_of = pd.read_excel(PAIRS_PATH, sheet_name="groups").set_index("group")["building"]
    pairs.insert(1, "building", pairs.group.map(building_of))

    sets = make_sets(pairs.group.value_counts().to_dict(), args.groups_per_set)
    rng = np.random.default_rng(args.seed)
    pairs["set"], pairs["test_fold"] = 0, 0
    for s, groups in enumerate(sets):
        part_of = assign_parts(pairs, groups, args.parts, rng)
        for index, part in part_of.items():
            pairs.loc[index, ["set", "test_fold"]] = [s + 1, s * args.parts + part + 1]
    folds = len(sets) * args.parts
    assert sorted(pairs.test_fold.unique()) == list(range(1, folds + 1))
    for fold in range(1, folds + 1):
        pairs[f"fold{fold}"] = np.where(pairs.test_fold == fold, "test", "train")

    pairs = pairs.sort_values(["group", "query", "knowledge"]).reset_index(drop=True)
    pairs.to_csv(SPLITS_PATH, index=False, encoding="utf-8-sig")

    print(f"쌍 {len(pairs)}개, group {pairs.group.nunique()}개 → 묶음 {len(sets)}개(묶음당 group {args.groups_per_set}개) "
          f"× {args.parts}등분 = fold {folds}개")
    summary = pd.DataFrame([{"fold": fold, "묶음": (fold - 1) // args.parts + 1,
                             "test": (pairs.test_fold == fold).sum(), "train": (pairs.test_fold != fold).sum(),
                             "test group 수": pairs.group[pairs.test_fold == fold].nunique()}
                            for fold in range(1, folds + 1)])
    print(summary.to_string(index=False))
    print(f"저장: {SPLITS_PATH}")


if __name__ == "__main__":
    main()
