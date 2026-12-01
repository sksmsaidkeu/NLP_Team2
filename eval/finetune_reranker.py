"""재정렬기 미세조정(실험 5b): bge-reranker-v2-m3에 LoRA를 붙여 seed마다 train 영상의 질문 데이터로만 학습한다(val·test 영상은 쓰지 않는다).
학습 쌍: 질문 → 그 질문이 달린 영상 자신의 설명이 정답(1), 같은 train 영상 풀의 다른 설명이 오답(0). 텍스트가 정답과 같은 설명은 오답에서 뺀다.
오답은 에폭마다 새로 뽑는다: 같은 건물 SAME_BUILDING_NEGATIVES개(어려운 오답) + 다른 건물 OTHER_BUILDING_NEGATIVES개.
실행: python eval/finetune_reranker.py --lr 5e-5 --epochs 4 [seed ...]   (seed 기본 0 1 2 3)
어댑터는 reranker.ADAPTER_DIR/lr<학습률>/seed<seed>/epoch<에폭>에 에폭마다 저장된다. 평가: evaluate_qa.py --reranker bge-ft-lr5e-5-ep2 --split val
"""
import argparse
import random
import time

import pandas as pd
import numpy as np

from data_loading import SEEDS, load_descriptions, load_splits
from reranker import BASE_MODEL, MAX_LENGTH, adapter_path

SAME_BUILDING_NEGATIVES = 4
OTHER_BUILDING_NEGATIVES = 3
MICRO_BATCH = 4          # 질문 하나(정답 1 + 오답 7 = 8쌍)를 4쌍씩 둘로 나눠 계산하고 한 번에 갱신한다(6GB GPU 메모리 때문)
WARMUP_FRACTION = 0.1
LORA_RANK, LORA_ALPHA, LORA_DROPOUT = 8, 16, 0.05


def training_questions(descriptions, train_videos, kinds=("inside", "outside")):
    return [(video, descriptions.at[video, f"query_{kind}"]) for video in train_videos for kind in kinds]


def sample_negatives(video, descriptions, train_videos, rng):
    """video의 정답과 다른 텍스트인 오답 설명들: 같은 건물에서 먼저, 다른 건물에서 이어서."""
    own_text, own_building = descriptions.at[video, "place_description"], descriptions.at[video, "building"]
    others = [other for other in train_videos if descriptions.at[other, "place_description"] != own_text]
    same = [other for other in others if descriptions.at[other, "building"] == own_building]
    different = [other for other in others if descriptions.at[other, "building"] != own_building]
    picked = rng.sample(same, min(SAME_BUILDING_NEGATIVES, len(same)))
    picked += rng.sample(different, min(OTHER_BUILDING_NEGATIVES + SAME_BUILDING_NEGATIVES - len(picked), len(different)))
    return [descriptions.at[other, "place_description"] for other in picked]


def train_seed(seed, learning_rate, epochs, descriptions, splits, torch, tools, with_sub=False):
    from peft import LoraConfig, get_peft_model
    tokenizer, load_base = tools
    train_videos = sorted(splits.video_id[splits[f"seed{seed}"] == "train"])
    assert not set(train_videos) & set(splits.video_id[splits[f"seed{seed}"] != "train"])
    kinds = ("inside", "outside", "inside_sub", "outside_sub") if with_sub else ("inside", "outside")
    questions = training_questions(descriptions, train_videos, kinds)
    label = ("sub" if with_sub else "") + learning_rate_label(learning_rate)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    model = get_peft_model(load_base(), LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                  target_modules=["query", "key", "value", "dense"], task_type="SEQ_CLS"))
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    total_steps, warmup_steps = epochs * len(questions), max(1, int(WARMUP_FRACTION * epochs * len(questions)))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup_steps, max(0.0, (total_steps - step) / (total_steps - warmup_steps))))

    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order, losses, started = rng.sample(questions, len(questions)), [], time.time()
        for video, question in order:
            texts = [descriptions.at[video, "place_description"]] + sample_negatives(video, descriptions, train_videos, rng)
            labels = torch.tensor([1.0] + [0.0] * (len(texts) - 1), device="cuda")
            for start in range(0, len(texts), MICRO_BATCH):
                chunk = slice(start, start + MICRO_BATCH)
                encoded = tokenizer([question] * len(texts[chunk]), texts[chunk], padding=True, truncation=True,
                                    max_length=MAX_LENGTH, return_tensors="pt").to("cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**encoded).logits.squeeze(-1).float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels[chunk], reduction="sum") / len(texts)
                loss.backward()
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
        model.save_pretrained(adapter_path(label, seed, epoch))
        print(f"seed {seed} epoch {epoch}/{epochs}: 질문당 평균 손실 {np.sum(losses) / len(questions):.4f}, {time.time() - started:.0f}초",
              flush=True)
    del model, optimizer
    torch.cuda.empty_cache()


def learning_rate_label(learning_rate):
    return f"{learning_rate:g}".replace("e-0", "e-")


def check_labels():
    assert learning_rate_label(5e-5) == "5e-5" and learning_rate_label(1e-4) == "0.0001"


def main():
    check_labels()
    parser = argparse.ArgumentParser(description="bge-reranker-v2-m3 LoRA 미세조정(seed별, train 영상만)")
    parser.add_argument("seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--lr", type=float, required=True, help="학습률. 어댑터 폴더·재정렬기 이름에 들어가는 형태는 5e-5, 0.0001")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--with-sub", action="store_true",
                        help="주관식 질문(query_*_sub)도 학습에 넣는다. 어댑터는 lrsub<학습률>, 재정렬기 이름 bge-ft-lrsub<학습률>-ep<에폭>")
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    descriptions, splits = load_descriptions(), load_splits()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def load_base():
        return AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).cuda()

    for seed in args.seeds:
        train_seed(seed, args.lr, args.epochs, descriptions, splits, torch, (tokenizer, load_base), args.with_sub)


if __name__ == "__main__":
    main()
