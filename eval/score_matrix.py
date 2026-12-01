"""재정렬기 점수표: answer_matrix.py와 같은 (영상 질문, 설명 텍스트) 쌍 전부에 재정렬기 원점수를 한 번씩 계산해 저장한다.
점수는 질문과 설명에만 의존하므로(사진 미사용) 한 번 계산해 두면 어떤 α·k·앙상블이든 오프라인으로 평가할 수 있다.
결과: results/rerank_scores_<재정렬기>.csv (video, qtype, text_id, score). 이미 있으면 건너뛴다.
실행: python eval/score_matrix.py bge mmarco jina-v2 ko-reranker
"""
import sys

import pandas as pd

from data_loading import load_descriptions, load_frames, load_splits, result_path
from answer_matrix import needed_pairs
from evaluate_qa import questions_of
from reranker import make_reranker


def main():
    splits, (frames, embeddings), descriptions = load_splits(), load_frames("dinov2"), load_descriptions()
    text_id = {t: i for i, t in enumerate(sorted(descriptions.place_description.unique()))}
    text_of = {i: t for t, i in text_id.items()}
    rows = [(video, kind, question, text_id[text])
            for video, text in sorted(needed_pairs(splits, frames, embeddings, descriptions))
            for kind, question, _ in questions_of(descriptions, video)]
    for name in sys.argv[1:]:
        path = result_path("rerank_scores", name, extension="csv")
        import os
        if os.path.exists(path):
            print(name, "이미 있음"); continue
        reranker = make_reranker(name)
        reranker.load()
        scores = []
        by_question = {}
        for video, kind, question, tid in rows:
            by_question.setdefault((video, kind, question), []).append(tid)
        for (video, kind, question), tids in by_question.items():
            for start in range(0, len(tids), 64):
                chunk = tids[start:start + 64]
                values = reranker.score(None, question, [text_of[t] for t in chunk], None)
                scores += [(video, kind, t, v) for t, v in zip(chunk, values)]
        pd.DataFrame(scores, columns=["video", "qtype", "text_id", "score"]).to_csv(path, index=False)
        print(name, len(scores), "저장", flush=True)


if __name__ == "__main__":
    main()
