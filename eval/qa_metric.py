"""QA 정확도 검사: 평가명세서.txt의 "정확도 검사" 부분을 그대로 옮긴 것 (수정하지 말 것, _YES_NO_MAP의 표시한 추가분만 예외).
전처리(문장부호·접두어·어미 제거, 예/아니오·고유어 숫자 통일, 띄어쓰기 제거) 후 완전 일치.
"""
import re
import string
import unicodedata

import numpy as np

# 영어 구두점 + 한국어/전각 문장부호
_PUNCTUATION_CHARACTERS = string.punctuation + '‘’´`_' + '“”「」『』《》〈〉【】·…。、，．！？：；（）［］～'

# 답 앞에 붙는 말 (구두점 제거 후에 지우므로 "정답:" 은 "정답" 이 된 상태다)
_ANSWER_PREFIXES = ['the answer is', '정답은', '대답은', '답은', '정답', '답']

# 답 뒤에 붙는 어미. "사이다"→"사" 같은 오작동을 막기 위해 긴 어미만 둔다
_ANSWER_SUFFIXES = ['입니다', '이에요', '예요']

# yes/no 표현을 "예" / "아니오" 로 통일
_YES_NO_MAP = {
    '예': '예', '네': '예', '응': '예', '맞음': '예', '맞아요': '예', '맞습니다': '예',
    'yes': '예', 'true': '예',
    '아니오': '아니오', '아니요': '아니오', '아뇨': '아니오', '아니': '아니오',
    '아님': '아니오', '아닙니다': '아니오', '아니에요': '아니오',
    'no': '아니오', 'false': '아니오',
    # 명세서에서 추가(팀 결정): 주관식 정답 22개가 "존재한다/있다/없다/존재하지 않는다"라서 예/아니오와 같게 본다
    '있다': '예', '있음': '예', '존재한다': '예', '존재함': '예',
    '없다': '아니오', '없음': '아니오', '존재하지': '아니오',
}

# 고유어 숫자만 바꾼다. 한자어(일, 이, 삼)는 "이"(this) 같은 다른 뜻과 겹쳐서 넣지 않는다
_DIGIT_MAP = {
    'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
    '영': '0', '하나': '1', '둘': '2', '셋': '3', '넷': '4', '다섯': '5',
    '여섯': '6', '일곱': '7', '여덟': '8', '아홉': '9', '열': '10',
}


def preprocess_answer(
    answer,
    punctuation_characters=_PUNCTUATION_CHARACTERS,
    replacement_character='',
    remove_spaces=False,
):
  """Function to preprocess Korean VQA answers."""

  def remove_llm_span_prefix(answer, prefix='<extra_id_0> '):
    """Remove span prefix added by some LLM."""
    if answer.startswith(prefix):
      return answer.replace(prefix, replacement_character)
    return answer

  def replace_punctuation(s):
    """Replace punctuation characters."""
    to_replace = set(punctuation_characters)
    return ''.join(replacement_character if c in to_replace else c for c in s)

  def remove_answer_prefix(s):
    """Remove '정답은', '답' ... at the start of the answer."""
    for prefix in _ANSWER_PREFIXES:
      if s.startswith(prefix + ' '):
        return s[len(prefix):]
    return s

  def standarize_words(s):
    """Standarize yes/no expressions, digits and sentence endings."""
    output = []
    tmp = s.split()
    for w in tmp:
      if w not in _YES_NO_MAP and w not in _DIGIT_MAP:
        for suffix in _ANSWER_SUFFIXES:
          if w.endswith(suffix) and len(w) > len(suffix):
            w = w[:-len(suffix)]
            break
      w = _YES_NO_MAP.get(w, w)
      w = _DIGIT_MAP.get(w, w)
      output.append(w)
    return ' '.join(output)

  def white_space_fix(s):
    """Remove superfluous whitespace."""
    return ' '.join(s.split())

  if answer is None or (isinstance(answer, float) and np.isnan(answer)):
    answer = ''
  answer = unicodedata.normalize('NFC', str(answer))   # 자모가 분리된(NFD) 한글을 합친다
  answer = answer.lower().replace('\n', ' ').replace('\t', ' ').strip()
  answer = remove_llm_span_prefix(answer)
  answer = replace_punctuation(answer)
  answer = white_space_fix(answer)
  answer = remove_answer_prefix(answer)
  answer = standarize_words(answer)
  answer = white_space_fix(answer)
  first_word = answer.split(' ')[0]
  if first_word in ('예', '아니오'):
    answer = first_word                               # "예 맞습니다" -> "예" (뒤 설명은 버린다)
  if remove_spaces:
    answer = answer.replace(' ', '')                  # 띄어쓰기 차이를 무시할 때

  return answer


def singleanswer_exact_match(references, candidates, remove_spaces=True ):
  """Compute exact match between references (N,) and candidates (N,).

  Returns:
    np.ndarray of bool, shape (N,).
  """
  references = np.asarray(references, dtype=object)
  candidates = np.asarray(candidates, dtype=object)
  assert references.ndim == 1 and references.shape == candidates.shape, \
      f'shape가 다름: {references.shape} vs {candidates.shape}'

  preprocessed_references = np.array(
      [preprocess_answer(r, remove_spaces=remove_spaces) for r in references], dtype=object)
  preprocessed_candidates = np.array(
      [preprocess_answer(c, remove_spaces=remove_spaces) for c in candidates], dtype=object)

  empty_reference = preprocessed_references == ''
  if empty_reference.any():
    raise ValueError(
        f'Reference answer is empty after preprocessing. index: {np.where(empty_reference)[0][:10]}')
  return preprocessed_references == preprocessed_candidates