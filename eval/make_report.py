"""평가 결과를 슬라이드 42 양식의 표(results/results_table_<임베딩>_<생성기>_spec.csv)와 seed×조건 예/아니오 혼동행렬 그림(confusion_matrices_…_spec.png)으로 정리한다. API 호출 없음.
입력: results/retrieval_<임베딩>.csv, qa_summary_<임베딩>_<생성기>_spec.csv, qa_calls_<임베딩>_<생성기>_spec.jsonl, data/splits.csv, data/video_descriptions.csv
혼동행렬은 evaluate_qa.py와 같게 계산한다: 정답은 현재 csv, 예측은 명세서 전처리 결과(예/아니오가 아니면 '기타'). 마지막 열은 seed 합산(같은 호출이 여러 seed의 test에 있으면 중복해서 센다).
옛 프롬프트(꼬리표 없는 파일)의 표·그림은 다시 만들지 않는다(옛 결과 파일은 그대로 둔다).
실행: python eval/make_report.py [--embeddings 이름] [--generator 이름]
"""
import argparse
import json

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loading import DEFAULT_GENERATOR, SEEDS, add_embeddings_argument, load_descriptions, load_splits, result_path
from evaluate_qa import BINARY_TYPES, PROMPT_VERSION, binary_label

LABELS = ["예", "아니오"]
CONDITIONS = (("echo", "EchoSight"), ("oracle", "Oracle"))
plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def make_results_table(embeddings, generator):
    retrieval = pd.read_csv(result_path("retrieval", embeddings, extension="csv"), index_col=0)
    qa_summary = pd.read_csv(result_path("qa_summary", embeddings, generator, PROMPT_VERSION, extension="csv"), index_col=0)
    qa_summary.index = [f"seed{name}" if str(name).isdigit() else str(name) for name in qa_summary.index]
    accuracy = {f"Acc({cond},{family})": f"Acc({name},{family})" for cond, name in CONDITIONS for family in ("binary", "sub")}
    table = retrieval.join(qa_summary[list(accuracy)].rename(columns=accuracy))
    table.index = [f"Seed {int(name[4:]) + 1}" if name.startswith("seed") else name for name in table.index]
    table = table.rename(index={"mean": "평균", "std": "표준편차", "random": "무작위 기준선"})
    table.loc["무작위 기준선", list(accuracy.values())] = float("nan")
    table.round(3).to_csv(result_path("results_table", embeddings, generator, PROMPT_VERSION, extension="csv"), encoding="utf-8-sig")
    print(table.round(3).to_string())


def draw_confusion(axis, calls, title):
    matrix = pd.crosstab(calls.truth, calls.pred).reindex(index=LABELS, columns=LABELS, fill_value=0)
    others = int((~calls.pred.isin(LABELS)).sum())
    axis.imshow(matrix.values, cmap="Blues", vmin=0, vmax=matrix.values.max())
    for row in range(2):
        for col in range(2):
            count = matrix.values[row, col]
            axis.text(col, row, int(count), ha="center", va="center", fontsize=14,
                      color="white" if count > matrix.values.max() / 2 else "black")
    axis.set_xticks([0, 1], LABELS)
    axis.set_yticks([0, 1], LABELS)
    axis.set_xlabel("예측")
    axis.set_ylabel("정답")
    axis.set_title(title + (f" (기타 {others})" if others else ""), fontsize=11)


def make_confusion_figure(embeddings, generator):
    splits, descriptions = load_splits(), load_descriptions()
    with open(result_path("qa_calls", embeddings, generator, PROMPT_VERSION, extension="jsonl"), encoding="utf-8") as file:
        calls = pd.DataFrame(map(json.loads, file))
    calls = calls[calls.qtype.isin(BINARY_TYPES)].copy()
    calls["truth"] = [str(descriptions.at[video, f"ground_truth_{kind}"]).strip() for video, kind in zip(calls.video, calls.qtype)]
    calls["pred"] = calls.raw.map(binary_label)
    figure, axes = plt.subplots(2, len(SEEDS) + 1, figsize=(16, 6.4))
    for row, (cond, name) in enumerate(CONDITIONS):
        summed = []
        for col, seed in enumerate(SEEDS):
            test_videos = set(splits.video_id[splits[f"seed{seed}"] == "test"])
            in_seed = calls[(calls.cond == cond) & calls.video.isin(test_videos)]
            summed.append(in_seed)
            draw_confusion(axes[row, col], in_seed, f"{name} · Seed {seed + 1}")
        draw_confusion(axes[row, len(SEEDS)], pd.concat(summed), f"{name} · seed 합산")
    figure.suptitle("예/아니오 Confusion Matrix (test, EchoSight는 사진×질문, Oracle은 질문 단위 건수)", fontsize=12)
    figure.tight_layout()
    path = result_path("confusion_matrices", embeddings, generator, PROMPT_VERSION, extension="png")
    figure.savefig(path, dpi=130)
    print("saved", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="평가 결과 표와 혼동행렬 그림")
    add_embeddings_argument(parser)
    parser.add_argument("--generator", default=DEFAULT_GENERATOR)
    args = parser.parse_args()
    make_results_table(args.embeddings, args.generator)
    make_confusion_figure(args.embeddings, args.generator)
