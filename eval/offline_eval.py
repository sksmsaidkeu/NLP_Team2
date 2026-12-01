"""오프라인 평가기: answer_matrix(정답표)와 rerank_scores(점수표)로 어떤 선택 정책이든 새 호출 없이 평가한다.
정책 = (재정렬기 조합, α, 후보 건물 수 k≤3). evaluate_qa.pick_description과 같은 규칙(minmax→α·건물확률+(1-α)·재정렬→argmax)이다.
영상 단위 평균 정확도(seed별 val/test 영상) → seed 평균, 그리고 영상 115개 기준 쌍체 부트스트랩을 함께 낸다.
"""
import json

import numpy as np
import pandas as pd

from data_loading import SEEDS, load_descriptions, load_frames, load_splits, result_path
from evaluate_qa import PHOTOS_PER_VIDEO, building_probabilities, questions_of
from reranker import minmax

GENERATOR = "claude-haiku-5-5"


class World:
    def __init__(self):
        self.splits, (self.frames, self.emb), self.desc = load_splits(), load_frames("dinov2"), load_descriptions()
        self.text_id = {t: i for i, t in enumerate(sorted(self.desc.place_description.unique()))}
        self.tid = {v: self.text_id[t] for v, t in zip(self.desc.index, self.desc.place_description)}
        s = self.splits
        self.bo = dict(zip(s.video_id, s.building))
        self.buildings = sorted(set(self.bo.values()))
        self.vob = {b: sorted(s.video_id[s.building == b]) for b in self.buildings}
        # 정답표: (video, qtype, text_id) -> 맞았나
        import glob
        base = result_path("answer_matrix", GENERATOR, extension="jsonl")[:-len(".jsonl")]
        runs = {}  # 같은 호출을 여러 번 부른 복제본(_r2, _r3 ...)이 있으면 셀마다 정답 확률(평균)로 쓴다
        for path in sorted(glob.glob(base + "*.jsonl")):
            with open(path, encoding="utf-8") as f:
                for r in map(json.loads, f):
                    runs.setdefault((r["video"], r["qtype"], r["text_id"]), []).append(r["pred"] == r["gt"])
        self.replicates = min(len(v) for v in runs.values())
        self.ok = {k: float(np.mean(v)) for k, v in runs.items()}
        self.scores = {}
        self.sets = {sp: {seed: set(s.video_id[s[f"seed{seed}"] == sp]) for seed in SEEDS} for sp in ("val", "test")}
        self.videos = sorted({v for sp in self.sets.values() for vs in sp.values() for v in vs})
        fv = self.frames.video_id.to_numpy()
        fb = self.frames.video_id.map(self.bo).to_numpy()
        self.queries = []  # (video, photo, ranked, probability)
        for v in self.videos:
            own = np.where(fv == v)[0]
            for q in own[np.linspace(0, len(own) - 1, PHOTOS_PER_VIDEO).round().astype(int)]:
                o = fv != v
                ranked, prob = building_probabilities(self.emb[q], self.emb[o], fb[o], self.buildings)
                self.queries.append((v, int(self.frames.frame_idx.iloc[q]), ranked, prob))
        self.questions = {v: questions_of(self.desc, v) for v in self.videos}

    def score(self, name):
        if name not in self.scores:
            t = pd.read_csv(result_path("rerank_scores", name, extension="csv"))
            self.scores[name] = {(r.video, r.qtype, r.text_id): r.score for r in t.itertuples()}
        return self.scores[name]

    def run(self, rerankers=("bge",), alpha=0.5, k=3, weights=None):
        """정책을 돌려 행(영상, 질문유형, 사진)별 결과를 돌려준다: DataFrame[video, qtype, photo, ok, bldg_ok]"""
        tables = [self.score(n) for n in rerankers]
        weights = weights or [1 / len(tables)] * len(tables)
        rows = []
        for v, photo, ranked, prob in self.queries:
            cands = [c for b in ranked[:k] for c in self.vob[b] if c != v]
            for kind, _, _ in self.questions[v]:
                if alpha < 1:
                    rer = sum(w * minmax([t[(v, kind, self.tid[c])] for c in cands]) for t, w in zip(tables, weights))
                else:
                    rer = np.zeros(len(cands))
                total = [alpha * prob[self.bo[c]] + (1 - alpha) * r for c, r in zip(cands, rer)]
                pick = cands[int(np.argmax(total))]
                rows.append((v, kind, photo, self.ok[(v, kind, self.tid[pick])], self.bo[pick] == self.bo[v]))
        return pd.DataFrame(rows, columns=["video", "qtype", "photo", "ok", "bldg_ok"])

    def best_possible(self, k=3, same_building_only=False):
        """질문마다 후보 중 맞게 답하는 설명이 하나라도 있으면 1 (정책이 아닌 상한)."""
        rows = []
        for v, photo, ranked, prob in self.queries:
            cands = [c for b in ranked[:k] for c in self.vob[b] if c != v]
            if same_building_only:
                cands = [c for c in cands if self.bo[c] == self.bo[v]]
            for kind, _, _ in self.questions[v]:
                rows.append((v, kind, photo, max([self.ok[(v, kind, self.tid[c])] for c in cands], default=0.0),
                             True))
        return pd.DataFrame(rows, columns=["video", "qtype", "photo", "ok", "bldg_ok"])

    def oracle(self):
        rows = [(v, kind, 0, self.ok[(v, kind, self.tid[v])], True) for v in self.videos for kind, _, _ in self.questions[v]]
        return pd.DataFrame(rows, columns=["video", "qtype", "photo", "ok", "bldg_ok"])

    def per_video(self, df, split):
        """split의 영상별 정확도(영상이 속한 모든 seed에서 같은 값이므로 영상당 1개)."""
        vs = sorted({v for seed in SEEDS for v in self.sets[split][seed]})
        return df[df.video.isin(vs)].groupby("video").ok.mean().reindex(vs)

    def seed_mean(self, df, split, col="ok"):
        vals = []
        for seed in SEEDS:
            sub = df[df.video.isin(self.sets[split][seed])]
            vals.append(sub.groupby("video")[col].mean().mean())
        return float(np.mean(vals)), float(np.std(vals))


def paired_bootstrap(a, b, n=20000, seed=0):
    """영상 단위 쌍체 부트스트랩: b-a 평균과 95% 신뢰구간."""
    x = (b - a).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)
