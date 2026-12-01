"""재정렬기 모음: 질문(과 질의 사진)에 대해 후보 영상 설명들의 관련도를 계산한다. 새 모델은 아래 클래스처럼 만들고 make_reranker에 이름을 추가하면 된다.
  __init__(이름)               가볍게: 이름만 저장한다. 모델은 여기서 불러오지 않는다(오타는 바로 알려야 하고, 재정렬이 필요 없으면 불러올 필요가 없다).
  load()                       재정렬이 필요할 때 실행: 모델을 준비한다. 여러 번 불러도 한 번만 준비해야 한다.
  score(photo, question, texts, seed) -> 점수 리스트(texts와 같은 순서, 클수록 관련 있음)
      photo = (video_id, frame_idx): 질의 사진. 사진을 쓰지 않는 재정렬기는 무시한다.
      seed: 분할 seed. uses_seed인 재정렬기만 쓰고(seed마다 따로 학습한 모델), 아니면 None이 오며 무시한다.
  uses_photo                   사진에 따라 점수가 달라지면 True. False이면 같은 질문·후보의 점수를 사진 3장이 공유한다(계산을 한 번만 한다).
  uses_seed                    seed마다 다른 모델이면 True. evaluate_qa가 seed별로 따로 평가하고 echo 호출 키에 seed를 붙인다.
점수 범위는 자유롭다(evaluate_qa가 minmax로 0~1로 맞춘다).
"""
import os
import re

import numpy as np

DEFAULT_RERANKER = "bge"
BASE_MODEL = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 512
# 미세조정 어댑터는 용량이 작지만 OneDrive 동기화·git에 올라가지 않도록 저장소 밖에 둔다.
ADAPTER_DIR = os.environ.get("RERANKER_ADAPTER_DIR", os.path.join(os.path.expanduser("~"), "reranker_adapters"))
FINETUNED_NAME = re.compile(r"bge-ft-lr(?P<lr>[0-9a-z.-]+)-ep(?P<epoch>\d+)")  # b2는 lr 앞에 sm/bce가 붙는다: bge-ft-lrsm0.0005-ep4
FOLD_PREFIX = "pair"  # 영상 쌍 fold별 어댑터(finetune_reranker_pair.py): bge-ft-lrpair0.0005-ep4 → lrpair0.0005/fold<f>/epoch4


def adapter_path(learning_rate, seed, epoch, unit="seed"):
    return os.path.join(ADAPTER_DIR, f"lr{learning_rate}", f"{unit}{seed}", f"epoch{epoch}")


class BgeReranker:
    """bge-reranker-v2-m3(추가 학습 없는 사전학습 모델). 질문과 설명 텍스트만 보고 사진은 쓰지 않는다."""
    uses_photo = False
    uses_seed = False
    model_name = BASE_MODEL
    model = None

    def __init__(self, name):
        self.name = name

    def load(self):
        if self.model is None:
            import torch
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name, device="cuda" if torch.cuda.is_available() else "cpu",
                                      model_kwargs={"torch_dtype": torch.float16})

    def score(self, photo, question, texts, seed=None):
        return [float(value) for value in self.model.predict([(question, text) for text in texts])]


class FinetunedBgeReranker:
    """bge-reranker-v2-m3 + LoRA(eval/finetune_reranker.py가 seed마다 train 영상으로만 학습). 이름: bge-ft-lr<학습률>-ep<에폭>, 예 bge-ft-lr5e-5-ep2."""
    uses_photo = False
    uses_seed = True
    batch_size = 16
    model = None

    def __init__(self, name):
        match = FINETUNED_NAME.fullmatch(name)
        assert match, f"이름 형식: bge-ft-lr<학습률>-ep<에폭> (받은 값: {name})"
        self.name, self.learning_rate, self.epoch = name, match["lr"], int(match["epoch"])
        # fold별 어댑터면 uses_fold: k-fold 평가가 fold마다 self.fold를 정하고 부른다(seed 인자는 쓰지 않는다)
        self.uses_fold = self.learning_rate.startswith(FOLD_PREFIX)
        self.uses_seed = not self.uses_fold
        self.unit, self.fold = ("fold" if self.uses_fold else "seed"), None

    def load(self):
        if self.model is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
            # fold 어댑터는 fp32로 계산한다: 상위 5개 점수가 거의 같을 때 bf16·fp16 반올림 차이가 minmax로 커져 픽이 바뀐다
            # (학습 안 한 어댑터도 fp16 bge와 픽이 달라짐). 기준선은 같은 경로의 ep0(학습 전 어댑터)로 잡는다.
            dtype = torch.float32 if self.uses_fold else torch.bfloat16
            self.base = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, dtype=dtype).cuda()
            self.model = False  # 첫 score에서 seed의 어댑터를 붙인다

    def use_seed(self, seed):
        from peft import PeftModel
        path, adapter = adapter_path(self.learning_rate, seed, self.epoch, self.unit), f"{self.unit}{seed}"
        if self.model is False:
            self.model = PeftModel.from_pretrained(self.base, path, adapter_name=adapter)
        elif adapter not in self.model.peft_config:
            self.model.load_adapter(path, adapter_name=adapter)
        self.model.set_adapter(adapter)
        self.model.eval()

    def score(self, photo, question, texts, seed=None):
        number = self.fold if self.uses_fold else seed
        assert number is not None, f"{self.name}: {self.unit} 번호가 없다 (fold 어댑터는 *_kfold.py에서만 쓴다)"
        self.use_seed(number)
        scores = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start:start + self.batch_size]
            encoded = self.tokenizer([question] * len(chunk), chunk, padding=True, truncation=True, max_length=MAX_LENGTH,
                                     return_tensors="pt").to("cuda")
            with self.torch.no_grad():
                scores += self.torch.sigmoid(self.model(**encoded).logits.squeeze(-1).float()).tolist()
        return scores


# 이름 -> HF 모델. 모두 sentence_transformers.CrossEncoder로 올라가는 텍스트 전용 재정렬기(Qwen 계열 제외).
# jina-v2는 CC-BY-NC-4.0(비상업)이고 trust_remote_code가 필요하다.
OTHER_RERANKERS = {
    "ko-reranker": ("Dongjin-kr/ko-reranker", False),
    "jina-v2": ("jinaai/jina-reranker-v2-base-multilingual", True),
    "mmarco": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", False),
}


class OtherReranker(BgeReranker):
    def __init__(self, name):
        super().__init__(name)
        self.model_name, self.trust_remote_code = OTHER_RERANKERS[name]

    def load(self):
        if self.model is None:
            import torch
            from sentence_transformers import CrossEncoder
            if self.trust_remote_code:  # jina 원격 코드가 transformers 5.x에서 사라진 함수를 불러온다: 옛 구현을 주입
                import transformers.models.xlm_roberta.modeling_xlm_roberta as xlm_roberta
                xlm_roberta.create_position_ids_from_input_ids = lambda ids, padding_idx, past=0: (
                    torch.cumsum(ids.ne(padding_idx).int(), dim=1) + past) * ids.ne(padding_idx).int() + padding_idx
            self.model = CrossEncoder(self.model_name, device="cuda" if torch.cuda.is_available() else "cpu",
                                      trust_remote_code=self.trust_remote_code, model_kwargs={"torch_dtype": torch.float16})


def make_reranker(name):
    if name == "bge":
        return BgeReranker(name)
    if name in OTHER_RERANKERS:
        return OtherReranker(name)
    if FINETUNED_NAME.fullmatch(name):
        return FinetunedBgeReranker(name)
    raise ValueError(f"알 수 없는 재정렬기 '{name}'. eval/reranker.py의 make_reranker에 추가하세요.")


def minmax(values):
    values = np.asarray(values, dtype=float)
    spread = values.max() - values.min()
    return (values - values.min()) / spread if spread > 0 else np.zeros_like(values)
