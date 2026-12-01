"""영상 쌍 Retrieval 평가: video_pairs.xlsx의 pairs 시트에서 video_id_1을 질의 영상, video_id_2를 지식(정답) 영상으로 본다.
pairs 시트는 groups 시트의 같은 장소 group마다 영상 순열(양방향)이라, 질의 영상의 정답 집합 = 같은 group의 나머지 영상 전부다
(load_pairs가 확인한다. 예전 조합(한 방향) 파일은 video_pairs_combination.xlsx). HEIC(사진) 항목이 들어간 쌍은 뺀다.
질의 영상의 프레임 임베딩 하나하나를 질의로 쓰고, 자기 영상을 뺀 나머지 모든 영상에 대해 '그 영상 프레임들과의 최대 코사인 유사도'로
영상 순위를 매긴다. 질의 영상 하나에 지식 영상이 여러 개면(쌍 여러 개) 정답 집합으로 묶고, 그중 가장 높은 정답의 순위(any-hit,
첫 정답 순위)로 Hit@k·MRR을 구한다. 프레임 → 질의 영상 → 전체 질의 영상 순으로 평균한다. 여기서 k는 영상 개수다.
seed 분할은 쓰지 않는다(질의 영상 자신만 빼고 나머지 영상이 모두 DB).
실행: python eval/evaluate_retrieval_qapair_all.py [--embeddings 이름] [--ks 1 2 4]
결과: results/retrieval_qapair_<이름>_group.csv (요약), results/retrieval_qapair_<이름>_group_queries.csv (질의 영상별)
"""
import argparse
import math
import os

import pandas as pd
import numpy as np

from data_loading import ROOT_DIR, add_embeddings_argument, load_frames, load_splits, result_path

PAIRS_PATH = os.path.join(ROOT_DIR, "video_pairs.xlsx")
COMBINATION_PAIRS_PATH = os.path.join(ROOT_DIR, "video_pairs_combination.xlsx")  # 순열로 바꾸기 전 (group 목록 순서의 조합)
PAIRS_TAG = "group"  # 결과 파일 꼬리표: 정답 = 같은 group의 나머지 영상 전부 (순열 쌍)
DEFAULT_KS = (1, 2, 4)


def is_photo(video):
    return video.upper().endswith(".HEIC")


def load_groups(path=PAIRS_PATH):
    """groups 시트: group 이름 → 영상 목록 (시트에 적힌 순서, HEIC 포함)."""
    groups = pd.read_excel(path, sheet_name="groups")
    return {row.group: str(row.video_ids).split("\n") for row in groups.itertuples()}


def load_pairs():
    pairs = pd.read_excel(PAIRS_PATH, sheet_name="pairs")[["video_id_1", "video_id_2"]].astype(str)
    photo = pairs.video_id_1.map(is_photo) | pairs.video_id_2.map(is_photo)
    print(f"쌍 {len(pairs)}개 중 HEIC가 들어간 {photo.sum()}개 제외 → {(~photo).sum()}개")
    pairs = pairs[~photo].rename(columns={"video_id_1": "query", "video_id_2": "knowledge"}).reset_index(drop=True)
    expected = {(a, b) for ids in load_groups().values() for a in ids for b in ids
                if a != b and not is_photo(a) and not is_photo(b)}
    assert set(map(tuple, pairs.to_numpy())) == expected and not pairs.duplicated().any(),         "pairs 시트가 groups 시트의 group별 순열(HEIC 제외)과 다르다"
    return pairs


def combination_gt():
    """순열로 바꾸기 전 정답 집합(group 목록에서 자기보다 뒤에 적힌 영상, HEIC 제외). 예전 호출 기록을 재사용할 때만 쓴다."""
    gt = {}
    for ids in load_groups().values():
        ids = [video for video in ids if not is_photo(video)]
        for i, video in enumerate(ids[:-1]):
            gt[video] = set(ids[i + 1:])
    return gt


def video_max_scores(frame_similarity, frame_video, videos):
    """frame_similarity: (질의 프레임, 전체 프레임). 영상마다 가장 비슷한 프레임의 유사도를 골라 (질의 프레임, 영상) 표로 돌려준다."""
    return np.stack([frame_similarity[:, frame_video == video].max(axis=1) for video in videos], axis=1)


def any_hit_ranks(scores, gt_columns):
    """scores: (질의 프레임, 후보 영상). 프레임마다 정답 영상들 중 가장 높은 것의 순위 = (정답이 아닌 후보 중 그보다 점수가 높은 수) + 1
    (동점은 정답에 유리하게)."""
    best = scores[:, gt_columns].max(axis=1)
    others = np.delete(scores, gt_columns, axis=1)
    return (others > best[:, None]).sum(axis=1) + 1


def rank_metrics(rank, ks):
    row = {"mean_rank": rank.mean()}
    for k in ks:
        row[f"Hit@{k}"] = (rank <= k).mean()
    row["MRR"] = (1 / rank).mean()
    return row


def random_metrics(gt_count, candidates, ks):
    """후보 candidates개 중 정답 gt_count개를 무작위로 섞었을 때 첫 정답 순위의 기대 Hit@k·MRR."""
    total = math.comb(candidates, gt_count)
    row = {f"Hit@{k}": 1 - math.comb(candidates - min(k, candidates), gt_count) / total for k in ks}
    row["MRR"] = sum(math.comb(candidates - r, gt_count - 1) / total / r for r in range(1, candidates - gt_count + 2))
    return row


def evaluate_queries(pairs, frames, embeddings, ks):
    """질의 영상마다 지식 영상 전부를 정답 집합으로 보고 any-hit 순위로 Hit@k·MRR (프레임 평균)."""
    frame_video = frames.video_id.to_numpy()
    videos = sorted(set(frame_video))
    missing = (set(pairs["query"]) | set(pairs["knowledge"])) - set(videos)
    assert not missing, f"임베딩에 없는 영상: {sorted(missing)}"

    rows = []
    for query, knowledge in pairs.groupby("query")["knowledge"].agg(lambda x: sorted(set(x))).items():
        query_frames = np.where(frame_video == query)[0]
        candidates = [video for video in videos if video != query]  # 자기 영상 제외
        scores = video_max_scores(embeddings[query_frames] @ embeddings.T, frame_video, candidates)
        rank = any_hit_ranks(scores, [i for i, video in enumerate(candidates) if video in knowledge])
        rows.append({"query": query, "knowledge": ";".join(knowledge), "gt_videos": len(knowledge), "frames": len(rank),
                     **rank_metrics(rank, ks)})
    return pd.DataFrame(rows), len(videos) - 1


def main():
    parser = argparse.ArgumentParser(description="영상 쌍(질의 영상 → 지식 영상) 검색 평가, any-hit")
    add_embeddings_argument(parser)
    parser.add_argument("--ks", nargs="+", type=int, default=list(DEFAULT_KS), help="Hit@k의 k (영상 개수)")
    args = parser.parse_args()

    pairs = load_pairs()
    frames, embeddings = load_frames(args.embeddings)
    per_query, candidates = evaluate_queries(pairs, frames, embeddings, args.ks)
    per_query["building"] = per_query["query"].map(load_splits().set_index("video_id")["building"])

    metrics = [f"Hit@{k}" for k in args.ks] + ["MRR"]
    table = per_query.groupby("building")[metrics].mean()
    table["질의 영상"] = per_query.groupby("building").size()
    table.loc["all"] = [*per_query[metrics].mean(), len(per_query)]
    random = pd.DataFrame([random_metrics(g, candidates, args.ks) for g in per_query.gt_videos])
    table.loc["random"] = [*random[metrics].mean(), np.nan]
    print(f"질의 영상 {len(per_query)}개, 쌍 {len(pairs)}개, 후보 영상 {candidates}개(자기 제외), any-hit(첫 정답 순위)")
    print(table.round(3).to_string())

    table.round(4).to_csv(result_path("retrieval_qapair", args.embeddings, PAIRS_TAG, extension="csv"), encoding="utf-8-sig")
    per_query.round(4).to_csv(result_path("retrieval_qapair", args.embeddings, PAIRS_TAG, "queries", extension="csv"),
                              index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
