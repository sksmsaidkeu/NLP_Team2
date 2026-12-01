"""영상 쌍 Retrieval 평가 + 텍스트 재정렬: evaluate_retrieval_qapair_all.py의 영상 검색 뒤에 상위 5개 영상을 재정렬기로 다시 정렬한다.
video_pairs.xlsx의 pairs 시트(HEIC 제외)에서 video_id_1을 질의 영상, video_id_2를 지식(정답) 영상으로 본다.
재정렬기는 질문이 필요하므로 샘플은 (질의 영상의 프레임 전부) × (질의 영상의 질문, 기본 4종: inside·outside·inside_sub·outside_sub)이다.
1) 샘플의 프레임 임베딩으로 자기 영상을 뺀 모든 영상을 '그 영상 프레임들과의 최대 코사인 유사도'로 정렬한다 (evaluate_retrieval_qapair_all와 같음).
2) 상위 5개 영상만 재정렬기(기본 bge-reranker-v2-m3, 추가 학습 없음)로 질문과 각 영상 설명(place_description)의 점수를 매기고,
   EchoSight test_reranker.py처럼 영상 유사도와 섞은 alpha × minmax(영상 최대 코사인 유사도) + (1 - alpha) × minmax(재정렬 점수)로
   다시 정렬한다 (minmax는 후보 5개 안에서, --alpha 기본 0.5, 0이면 재정렬 점수만). 6위 이하는 1)의 순서 그대로다. 텍스트는 한국어 원문 그대로 쓴다 (영어 번역은 *_lavis 스크립트만 쓴다).
   설명은 evaluate_qa_pair_all.py와 같이 덮어쓴 DB(qdesc)를 쓴다: 질의 영상마다 그 지식 영상들의 설명을 질의 영상 설명으로 바꾼다.
질의 영상의 지식 영상 전부를 정답 집합으로 보고 그중 가장 높은 정답의 순위(any-hit, 첫 정답 순위)로 Hit@k·MRR을 구해
샘플 → 질의 영상 → 전체 질의 영상 순으로 평균한다(k는 영상 개수). 같은 샘플로 재정렬 전 순위도 같이 낸다.
실행: python eval/evaluate_retrieval_qapair_reranker_all.py [--embeddings 이름] [--reranker bge] [--top 5] [--alpha 0.5]
        [--ks 1 2 4] [--qtypes inside outside inside_sub outside_sub]
결과: results/retrieval_qapair_reranker_<임베딩>_<재정렬기>_top<k>_a<alpha>_qdesc_group.csv (요약), ..._queries.csv (질의 영상별)
재정렬기는 torch·sentence-transformers가 필요하다 (echo 환경).
"""
import argparse

import pandas as pd
import numpy as np

from data_loading import add_embeddings_argument, load_descriptions, load_frames, load_splits, result_path
from evaluate_qa import QUESTION_TYPES, questions_of
from evaluate_qa_pair_all import VIDEO_WEIGHT, knowledge_text, mix_scores
from evaluate_retrieval_qapair_all import DEFAULT_KS, PAIRS_TAG, load_pairs, rank_metrics, video_max_scores
from reranker import DEFAULT_RERANKER, make_reranker

TOP_VIDEOS = 5


def make_samples(pairs, frames, descriptions, kinds):
    """질의 영상 × 프레임 × 질문 종류 샘플 표 (정답이 빈 질문은 뺀다)."""
    rows = []
    for query in sorted(pairs["query"].unique()):
        questions = questions_of(descriptions, query, kinds)
        for frame_index in np.where(frames.video_id.to_numpy() == query)[0]:
            for kind, question, _ in questions:
                rows.append({"query": query, "frame_index": frame_index, "qtype": kind, "question": question})
    return pd.DataFrame(rows)


def ranked_videos(samples, frames, embeddings):
    """샘플마다 자기 영상을 뺀 전체 영상의 순서와 그 유사도 (최대 코사인 유사도 내림차순, 프레임마다 한 번만 계산)."""
    frame_video = frames.video_id.to_numpy()
    videos = np.array(sorted(set(frame_video)))
    order_of_frame = {}
    for frame_index, query in samples[["frame_index", "query"]].drop_duplicates().itertuples(index=False):
        scores = video_max_scores(embeddings[[frame_index]] @ embeddings.T, frame_video, videos)[0]
        order = [i for i in np.argsort(-scores, kind="stable") if videos[i] != query]  # 자기 영상 제외
        order_of_frame[frame_index] = ([videos[i] for i in order], [float(scores[i]) for i in order])
    ranked = samples.frame_index.map(order_of_frame)
    return ranked.str[0], ranked.str[1]


def rerank_top(samples, descriptions, gt_videos, reranker, top, alpha):
    """샘플마다 상위 top개 영상을 질문-설명(덮어쓴 DB) 점수와 영상 유사도를 섞은 점수(mix_scores)로 다시 정렬하고 나머지는 그대로
    붙인다. 재정렬 점수는 같은 (질의 영상, 질문, 후보 목록)이면 한 번만 계산한다 (덮어쓴 설명이 질의 영상마다 달라서 질의 영상도
    키에 넣는다). 영상 유사도는 프레임마다 달라서 섞기는 샘플마다 한다."""
    reranker.load()
    cache = {}
    reranked = []
    for query, frame_index, question, order, similarities in zip(samples["query"], samples.frame_index, samples.question,
                                                                 samples.order, samples.similarity):
        head = order[:top]
        key = ((query, frame_index) if reranker.uses_photo else query, question, tuple(head))
        if key not in cache:
            texts = [knowledge_text(query, video, descriptions, gt_videos) for video in head]
            cache[key] = reranker.score((query, frame_index), question, texts)
        mixed = mix_scores(similarities[:top], cache[key], alpha)
        reranked.append([head[i] for i in np.argsort(-mixed, kind="stable")] + order[top:])
    print(f"재정렬 {len(cache)}건 (샘플 {len(samples)}개), alpha {alpha:g}", flush=True)
    return reranked


def query_metrics(gt_videos, samples, column, ks):
    """질의 영상마다 그 샘플들에서 정답(지식) 영상들 중 가장 앞선 것의 순위(any-hit) → Hit@k·MRR 평균."""
    rows = []
    for query, group in samples.groupby("query"):
        knowledge = sorted(gt_videos[query])
        rank = np.array([min(order.index(video) for video in knowledge) + 1 for order in group[column]])
        rows.append({"query": query, "knowledge": ";".join(knowledge), "gt_videos": len(knowledge), "samples": len(rank),
                     **rank_metrics(rank, ks)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="영상 쌍 검색 평가 + 상위 영상 텍스트 재정렬 (한국어)")
    add_embeddings_argument(parser)
    parser.add_argument("--reranker", default=DEFAULT_RERANKER,
                        help="eval/reranker.py의 make_reranker가 아는 이름 (seed마다 학습한 재정렬기는 쓸 수 없다)")
    parser.add_argument("--top", type=int, default=TOP_VIDEOS, help="재정렬할 상위 영상 수")
    parser.add_argument("--alpha", type=float, default=VIDEO_WEIGHT,
                        help="영상 유사도 가중치 (재정렬 점수는 1-alpha). 0이면 재정렬 점수만 쓴다")
    parser.add_argument("--ks", nargs="+", type=int, default=list(DEFAULT_KS), help="Hit@k의 k (영상 개수)")
    parser.add_argument("--qtypes", nargs="+", default=list(QUESTION_TYPES), choices=QUESTION_TYPES, help="재정렬에 쓸 질문 종류")
    args = parser.parse_args()
    assert 0 <= args.alpha <= 1, "--alpha는 0~1"
    reranker = make_reranker(args.reranker)
    assert not reranker.uses_seed, "쌍 평가는 seed 분할이 없어서 seed마다 학습한 재정렬기를 쓸 수 없다"

    pairs, descriptions = load_pairs(), load_descriptions()
    frames, embeddings = load_frames(args.embeddings)
    samples = make_samples(pairs, frames, descriptions, args.qtypes)
    samples["order"], samples["similarity"] = ranked_videos(samples, frames, embeddings)
    gt_videos = pairs.groupby("query")["knowledge"].agg(set).to_dict()
    samples["reranked"] = rerank_top(samples, descriptions, gt_videos, reranker, args.top, args.alpha)
    print(f"질의 영상 {samples['query'].nunique()}개, 쌍 {len(pairs)}개, 샘플 {len(samples)}개 "
          f"(종류별 {samples.qtype.value_counts().to_dict()}), 후보 영상 {len(samples.order.iloc[0])}개(자기 제외)")

    metrics = [f"Hit@{k}" for k in args.ks] + ["MRR"]
    before = query_metrics(gt_videos, samples, "order", args.ks)
    after = query_metrics(gt_videos, samples, "reranked", args.ks)
    per_query = after.join(before[metrics + ["mean_rank"]].add_suffix("(재정렬 전)"))
    per_query["building"] = per_query["query"].map(load_splits().set_index("video_id")["building"])

    columns = metrics + [f"{metric}(재정렬 전)" for metric in metrics]
    table = per_query.groupby("building")[columns].mean()
    table["질의 영상"] = per_query.groupby("building").size()
    table.loc["all"] = [*per_query[columns].mean(), len(per_query)]
    print(f"재정렬기 {args.reranker}, 상위 {args.top}개 재정렬 (6위 이하 순서는 그대로), alpha {args.alpha:g}, 덮어쓴 설명(qdesc)")
    print(table.round(3).to_string())

    tags = (args.embeddings, args.reranker, f"top{args.top}", f"a{args.alpha:g}")
    if sorted(args.qtypes) != sorted(QUESTION_TYPES):
        tags += ("-".join(args.qtypes),)
    tags += ("qdesc", PAIRS_TAG)
    table.round(4).to_csv(result_path("retrieval_qapair_reranker", *tags, extension="csv"), encoding="utf-8-sig")
    per_query.round(4).to_csv(result_path("retrieval_qapair_reranker", *tags, "queries", extension="csv"),
                             index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
