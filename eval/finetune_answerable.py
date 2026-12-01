"""재정렬기 미세조정 b2: '답변 가능성' 라벨로 bge-reranker-v2-m3에 LoRA를 붙인다(seed마다 그 seed의 train 영상 질문만 사용).
라벨: 정답표(answer_matrix 3회 호출 평균)에서 (질문, 후보 설명)이 그 질문에 맞게 답하게 했는가(0, 1/3, 2/3, 1).
학습 질문: 후보 정오가 서로 다른 질문만. 후보 텍스트는 그 seed의 train 영상 설명으로 제한하고 자기 영상 설명은 뺀다(추론 때 후보가 아니다).
손실: softmax = 질문마다 [정확도 최고인 후보 1개 + 나머지에서 NEGATIVES개] 중 정답 고르기(EchoSight 방식 contrastive), bce = 같은 후보 묶음에 정확도를 소프트 라벨로 BCE.
어댑터: reranker.ADAPTER_DIR/lr<sm|bce><학습률>/seed<seed>/epoch<에폭>. 평가: score_matrix_ft.py bge-ft-lrsm0.0005-ep4
--building-aware(b3): 질문 영상과 다른 건물의 후보는 정확도와 상관없이 라벨 0, 정답은 같은 건물 후보 중에서만, 같은 건물 오답을 NEGATIVES의 절반까지 넣는다(어댑터 이름 앞에 bld).
실행: python eval/finetune_answerable.py --loss softmax --lr 5e-4 --epochs 4 [seed ...]   (--dry는 질문 수만 세고 끝)
"""
import argparse
import json
import random
import time

import pandas as pd
import numpy as np

from data_loading import RESULTS_DIR, SEEDS, load_descriptions, load_splits
from evaluate_qa import questions_of
from finetune_reranker import LORA_ALPHA, LORA_DROPOUT, LORA_RANK, MICRO_BATCH, WARMUP_FRACTION, learning_rate_label
from reranker import BASE_MODEL, MAX_LENGTH, adapter_path

NEGATIVES = 12
MATRIX_FILES = [f"{RESULTS_DIR}/answer_matrix_claude-haiku-5-5{tag}.jsonl" for tag in ("", "_r2", "_r3")]


def load_matrix():
    tables = [pd.DataFrame([json.loads(line) for line in open(path, encoding="utf-8")]) for path in MATRIX_FILES]
    cells = tables[0][["video", "qtype", "text_id"]].copy()
    cells["accuracy"] = sum((table["pred"] == table["gt"]).astype(float) for table in tables) / len(tables)
    return cells


def seed_questions(seed, cells, descriptions, splits, building_aware=False):
    """seed의 학습 질문 [(질문, 후보 텍스트들, 라벨 배열, 같은 건물 여부 배열)]. 라벨이 모두 같은 질문은 신호가 없어 뺀다.
    building_aware: 질문 영상과 다른 건물의 후보는 정확도와 상관없이 라벨 0으로 둔다(정답은 같은 건물 후보 중에서만 나온다)."""
    texts = sorted(descriptions.place_description.unique())
    train = set(splits.video_id[splits[f"seed{seed}"] == "train"])
    train_texts = {descriptions.at[video, "place_description"] for video in train}
    buildings_of_text = {}
    for video in descriptions.index:
        buildings_of_text.setdefault(descriptions.at[video, "place_description"], set()).add(descriptions.at[video, "building"])
    questions, items = {}, []
    for video in train:
        questions.update({(video, kind): question for kind, question, _ in questions_of(descriptions, video)})
    for (video, kind), group in cells[cells.video.isin(train)].groupby(["video", "qtype"]):
        own = descriptions.at[video, "place_description"]
        group = group[[texts[i] != own and texts[i] in train_texts for i in group.text_id]]
        candidates = [texts[i] for i in group.text_id]
        same = np.array([descriptions.at[video, "building"] in buildings_of_text[text] for text in candidates], dtype=bool)
        labels = group.accuracy.to_numpy() * (same if building_aware else 1)
        if len(group) >= 2 and labels.max() > labels.min():
            assert own not in candidates and set(candidates) <= train_texts
            items.append((questions[(video, kind)], candidates, labels, same))
    return items


def train_seed(seed, loss_kind, learning_rate, epochs, items, torch, tools, building_aware=False):
    from peft import LoraConfig, get_peft_model
    tokenizer, load_base = tools
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = get_peft_model(load_base(), LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                  target_modules=["query", "key", "value", "dense"], task_type="SEQ_CLS"))
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    total_steps, warmup_steps = epochs * len(items), max(1, int(WARMUP_FRACTION * epochs * len(items)))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup_steps, max(0.0, (total_steps - step) / (total_steps - warmup_steps))))
    label = ("bld" if building_aware else "") + ("sm" if loss_kind == "softmax" else "bce") + learning_rate_label(learning_rate)

    for epoch in range(1, epochs + 1):
        model.train()
        losses, started, peak = [], time.time(), 0
        for question, candidates, accuracy, same in rng.sample(items, len(items)):
            best = [i for i in range(len(accuracy)) if accuracy[i] == accuracy.max()]
            rest = [i for i in range(len(accuracy)) if accuracy[i] < accuracy.max()]
            if building_aware:  # 같은 건물 오답(어려운 오답)을 NEGATIVES의 절반까지 먼저 넣고, 나머지는 다른 건물 후보로 채운다
                same_rest = [i for i in rest if same[i]]
                negatives = rng.sample(same_rest, min(NEGATIVES // 2, len(same_rest)))
                other_rest = [i for i in rest if i not in negatives]
                negatives += rng.sample(other_rest, min(NEGATIVES - len(negatives), len(other_rest)))
                picked = [rng.choice(best)] + negatives
            else:
                picked = [rng.choice(best)] + rng.sample(rest, min(NEGATIVES, len(rest)))
            logits = []
            for start in range(0, len(picked), MICRO_BATCH):
                chunk = picked[start:start + MICRO_BATCH]
                encoded = tokenizer([question] * len(chunk), [candidates[i] for i in chunk], padding=True, truncation=True,
                                    max_length=MAX_LENGTH, return_tensors="pt").to("cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits.append(model(**encoded).logits.squeeze(-1).float())
            logits = torch.cat(logits)
            if loss_kind == "softmax":
                loss = -torch.log_softmax(logits, dim=0)[0]
            else:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.tensor(accuracy[picked], dtype=torch.float32, device="cuda"))
            loss.backward()
            losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        model.save_pretrained(adapter_path(label, seed, epoch))
        print(f"seed {seed} epoch {epoch}/{epochs}: 질문당 평균 손실 {np.mean(losses):.4f}, {time.time() - started:.0f}초, 최대 GPU {peak:.1f}GB",
              flush=True)
    del model, optimizer
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="b2: 답변 가능성 라벨 LoRA 미세조정(seed별, train 영상 질문만)")
    parser.add_argument("seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--loss", choices=["softmax", "bce"], required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--dry", action="store_true", help="학습 질문 수만 세고 끝")
    parser.add_argument("--building-aware", action="store_true", help="b3: 다른 건물 후보는 라벨 0, 같은 건물 오답을 절반까지 넣음 (어댑터 이름 앞에 bld)")
    args = parser.parse_args()
    descriptions, splits, cells = load_descriptions(), load_splits(), load_matrix()
    items_of = {seed: seed_questions(seed, cells, descriptions, splits, args.building_aware) for seed in args.seeds}
    for seed, items in items_of.items():
        print(f"seed {seed}: 학습 질문 {len(items)}, 질문당 후보 평균 {np.mean([len(c) for _, c, _, _ in items]):.1f}, "
              f"같은 건물 후보 평균 {np.mean([s.sum() for _, _, _, s in items]):.1f}", flush=True)
    if args.dry:
        return
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def load_base():
        return AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).cuda()

    for seed in args.seeds:
        train_seed(seed, args.loss, args.lr, args.epochs, items_of[seed], torch, (tokenizer, load_base), args.building_aware)


if __name__ == "__main__":
    main()
