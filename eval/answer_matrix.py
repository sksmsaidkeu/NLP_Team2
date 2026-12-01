"""정답표: 후보가 될 수 있는 모든 (영상 질문, 설명 텍스트) 쌍에 대해 답변 모델을 한 번씩 부른다.
이 표가 있으면 어떤 선택 정책(재정렬기·α·k·앙상블)이든 새 호출 없이 정확히 평가할 수 있고,
질문마다 '후보 중 최선을 골랐을 때'의 진짜 상한도 잴 수 있다.
후보 범위: val·test에 한 번이라도 나오는 영상 115개, 사진 3장마다 DINOv2 상위 3개 건물의 다른 영상 설명 + 자기 영상 설명.
같은 텍스트는 한 번만 부른다. 결과: results/answer_matrix_<생성기>.jsonl (이어서 실행 가능).
실행: python eval/answer_matrix.py [--limit N]   (limit은 시험용)
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import numpy as np

from data_loading import SEEDS, DEFAULT_GENERATOR, load_descriptions, load_frames, load_splits, result_path
from evaluate_qa import (CANDIDATE_BUILDINGS, PHOTOS_PER_VIDEO, build_prompt, building_probabilities, call_model,
                         questions_of)
from generators import make_generator


def needed_pairs(splits, frames, embeddings, descriptions):
    building_of = dict(zip(splits.video_id, splits.building))
    buildings = sorted(set(building_of.values()))
    videos_of = {b: sorted(splits.video_id[splits.building == b]) for b in buildings}
    frame_video = frames.video_id.to_numpy()
    frame_building = frames.video_id.map(building_of).to_numpy()
    videos = sorted({v for s in SEEDS for sp in ("val", "test") for v in splits.video_id[splits[f"seed{s}"] == sp]})
    pairs = set()
    for video in videos:
        pairs.add((video, descriptions.at[video, "place_description"]))
        own = np.where(frame_video == video)[0]
        for query in own[np.linspace(0, len(own) - 1, PHOTOS_PER_VIDEO).round().astype(int)]:
            other = frame_video != video
            ranked, _ = building_probabilities(embeddings[query], embeddings[other], frame_building[other], buildings)
            for building in ranked[:CANDIDATE_BUILDINGS]:
                pairs.update((video, descriptions.at[c, "place_description"]) for c in videos_of[building] if c != video)
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--generator", default=DEFAULT_GENERATOR)
    parser.add_argument("--replicate", type=int, default=1, help="2 이상이면 같은 호출을 다시 불러 별도 파일(_r2 …)에 저장 (호출 노이즈 평균용)")
    args = parser.parse_args()
    splits, (frames, embeddings), descriptions = load_splits(), load_frames("dinov2"), load_descriptions()
    texts = sorted(descriptions.place_description.unique())
    text_id = {t: i for i, t in enumerate(texts)}
    jobs = []
    for video, text in sorted(needed_pairs(splits, frames, embeddings, descriptions)):
        for kind, question, truth in questions_of(descriptions, video):
            jobs.append({"key": f"{video}|{kind}|{text_id[text]}", "video": video, "qtype": kind, "text_id": text_id[text],
                         "gt": truth, "prompt": build_prompt(text, question)})
    path = result_path("answer_matrix", args.generator, *(() if args.replicate == 1 else (f"r{args.replicate}",)), extension="jsonl")
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            done = {json.loads(line)["key"] for line in file}
    todo = [job for job in jobs if job["key"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"전체 {len(jobs)}건, 이미 {len(done)}건, 이번에 {len(todo)}건", flush=True)
    generator = make_generator(args.generator)
    generator.load()
    with ThreadPoolExecutor(generator.max_workers) as pool, open(path, "a", encoding="utf-8") as file:
        for count, record in enumerate(pool.map(lambda job: call_model(generator, job), todo), 1):
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            if count % 500 == 0:
                print(f"{count}/{len(todo)}", flush=True)
    print("끝")


if __name__ == "__main__":
    main()
