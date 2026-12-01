"""재정렬기 vs bge(새 방식, echo) 쌍비교: 같은 seed·영상·사진·질문종류끼리 짝짓고, 서로 다른 영상 단위 부트스트랩 95% 구간.
지표는 summarize와 같다: seed별로 영상별 정확도 평균 → seed 평균. 실행: term_project에서 python paired_ci.py 이름...
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "eval")
from data_loading import load_splits, load_descriptions
from qa_metric import singleanswer_exact_match
from evaluate_qa import BINARY_TYPES

R = "results/qa_calls_dinov2_claude-haiku-5-5_spec{}.jsonl"
splits, desc = load_splits(), load_descriptions()


def load(tag):
    df = pd.DataFrame(json.loads(l) for l in open(R.format(tag), encoding="utf-8"))
    df = df[df.cond == "echo"].copy()
    truth = [str(desc.at[v, f"ground_truth_{k}"]).strip() for v, k in zip(df.video, df.qtype)]
    df["correct"] = singleanswer_exact_match(np.array(truth), df.raw.to_numpy()).astype(float)
    df["family"] = np.where(df.qtype.isin(BINARY_TYPES), "binary", "sub")
    if "seed" not in df:
        df["seed"] = np.nan
    return df


def per_video(df, seed, family, by_seed):
    vids = set(splits.video_id[splits[f"seed{seed}"] == "test"])
    d = df[df.video.isin(vids) & (df.family == family)]
    if by_seed:
        d = d[d.seed == seed]
    return d.groupby("video")[["correct", "pick_building_ok"]].mean()


base = load("")
rng = np.random.default_rng(0)
all_videos = sorted(set().union(*[set(splits.video_id[splits[f"seed{s}"] == "test"]) for s in range(4)]))
for name in sys.argv[1:]:
    df, by_seed = load("_" + name), name.startswith("bge-ft")
    for family in ("binary", "sub"):
        diffs = {s: per_video(df, s, family, by_seed).correct - per_video(base, s, family, False).correct for s in range(4)}
        assert all(d.notna().all() for d in diffs.values()), "짝이 안 맞는 영상이 있다"
        point = np.mean([d.mean() for d in diffs.values()])
        boots = []
        for _ in range(5000):
            sample = pd.Series(rng.choice(all_videos, len(all_videos))).value_counts()
            vals = []
            for s, d in diffs.items():
                w = sample.reindex(d.index).fillna(0)
                if w.sum():
                    vals.append((d * w).sum() / w.sum())
            boots.append(np.mean(vals))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        acc = np.mean([per_video(df, s, family, by_seed).correct.mean() for s in range(4)])
        bld = np.mean([per_video(df, s, family, by_seed).pick_building_ok.mean() for s in range(4)])
        print(f"{name:24s} {family:6s} acc {acc:.3f}  Δ {point*100:+.1f}%p [{lo*100:+.1f}, {hi*100:+.1f}]  건물 {bld:.3f}")
