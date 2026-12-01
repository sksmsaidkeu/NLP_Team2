"""LoRA 재정렬기 점수표: seed마다 다른 어댑터로 그 seed의 val·test 영상 쌍에만 점수를 계산한다.
결과: results/rerank_scores_<이름>_seed<seed>.csv.  실행: python eval/score_matrix_ft.py bge-ft-lr0.0005-ep4 [seed ...]
"""
import sys

import pandas as pd

from data_loading import SEEDS, load_descriptions, load_frames, load_splits, result_path
from answer_matrix import needed_pairs
from evaluate_qa import questions_of
from reranker import make_reranker


def main():
    name = sys.argv[1]
    splits, (frames, embeddings), descriptions = load_splits(), load_frames("dinov2"), load_descriptions()
    text_id = {t: i for i, t in enumerate(sorted(descriptions.place_description.unique()))}
    text_of = {i: t for t, i in text_id.items()}
    pairs = sorted(needed_pairs(splits, frames, embeddings, descriptions))
    reranker = make_reranker(name)
    reranker.load()
    for seed in [int(s) for s in sys.argv[2:]] or SEEDS:
        videos = set(splits.video_id[splits[f"seed{seed}"].isin(["val", "test"])])
        by_question = {}
        for video, text in pairs:
            if video in videos:
                for kind, question, _ in questions_of(descriptions, video):
                    by_question.setdefault((video, kind, question), []).append(text_id[text])
        out = []
        for (video, kind, question), tids in by_question.items():
            for start in range(0, len(tids), 64):
                chunk = tids[start:start + 64]
                out += [(video, kind, t, s) for t, s in zip(chunk, reranker.score(None, question, [text_of[t] for t in chunk], seed))]
        pd.DataFrame(out, columns=["video", "qtype", "text_id", "score"]).to_csv(result_path("rerank_scores", name, f"seed{seed}", extension="csv"), index=False)
        print("seed", seed, len(out), flush=True)


if __name__ == "__main__":
    main()
