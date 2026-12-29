"""Pure scoring helpers for Forge's public benchmarks.

Everything here is deterministic and has no network, model, or `datasets`
dependency, so the scorer can be tested offline and reused by the server
(for example, to compare two saved evaluations).

Scoring rules, in short:
  * Reasoning blocks (<think>...</think>) are removed before any answer is read.
    A block that is opened but never closed means the model ran out of tokens
    mid-thought, so the item is scored as unparsed rather than guessed.
  * Multiple choice: an explicit "answer is X" marker wins, then a bare letter
    on the last line. Prose never counts, so "A cat..." is not answer A.
  * Numbers: a \\boxed{}, a "####" marker, or an "answer is" marker wins, then
    the last number. Values compare numerically, so 12.0 == 12 and 1,000 == 1000.
  * Every item records how it was parsed, so unparsed rates are visible.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

PROMPT_VERSION = "3"
LETTERS = "ABCDEFGHIJ"
THINK_BLOCK_RE = re.compile(r"<(?:think|thinking)>.*?</(?:think|thinking)>", re.DOTALL)
THINK_OPEN_RE = re.compile(r"<(?:think|thinking)>")

# Letter after an explicit answer marker, e.g. "answer is C", "Answer: (b)".
_CHOICE_MARKER_RE = re.compile(
    r"(?:final\s+answer|answer|correct\s+(?:option|choice|answer))\s*(?:is|=|:|-)?\s*[\(\[\*\"'`]*\s*([A-Za-z])(?![A-Za-z])",
    re.IGNORECASE,
)
# A bare option letter on the final line, e.g. "B", "**C**", "(D)." (uppercase only).
_BARE_LETTER_RE = re.compile(r"^[\(\[\*\s]*([A-J])[\)\]\*\.\s!]*$")
_BOXED_CHOICE_RE = re.compile(r"\\boxed\s*\{\s*([A-J])\s*\}", re.IGNORECASE)
_ANSWER_TAG_RE = re.compile(r"<answer>\s*([A-J])\s*</answer>", re.IGNORECASE)
_JSON_CHOICE_RE = re.compile(r'"(?:answer|choice|label)"\s*:\s*"?([A-J])"?', re.IGNORECASE)

_NUMBER = r"[-+]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_HASH_RE = re.compile(r"####\s*(" + _NUMBER + ")")
_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_FRACTION_RE = re.compile(r"\\[dt]?frac\{\s*(" + _NUMBER + r")\s*\}\{\s*(" + _NUMBER + r")\s*\}")
_NUMBER_MARKER_RE = re.compile(r"answer\s*(?:is|=|:)?\s*\**\s*(" + _NUMBER + ")", re.IGNORECASE)
_ANY_NUMBER_RE = re.compile(_NUMBER)


# ---- Reasoning-aware visible answer -------------------------------------

def visible_answer(text: str) -> tuple[str, bool]:
    """Return (text with reasoning removed, truncated).

    truncated is True when a reasoning block is opened but never closed:
    the model ran out of tokens while still thinking, so there is no answer.
    """
    text = text or ""
    cleaned = THINK_BLOCK_RE.sub("", text)
    if THINK_OPEN_RE.search(cleaned):
        return "", True
    return cleaned, False


# ---- Multiple choice -----------------------------------------------------

@dataclass(frozen=True)
class ChoiceParse:
    letter: str
    method: str  # "marker", "last_line", "truncated", or "unparsed"


def parse_choice(text: str, letters: str = "ABCD") -> ChoiceParse:
    """Read the chosen option letter from a model response."""
    visible, truncated = visible_answer(text)
    if truncated:
        return ChoiceParse("", "truncated")
    valid = set(letters.upper())
    explicit = []
    for pattern in (_BOXED_CHOICE_RE, _ANSWER_TAG_RE, _JSON_CHOICE_RE):
        explicit.extend((match.start(), match.group(1).upper()) for match in pattern.finditer(visible))
    explicit = [(pos, letter) for pos, letter in explicit if letter in valid]
    if explicit:
        return ChoiceParse(max(explicit, key=lambda item: item[0])[1], "explicit")
    visible = re.sub(r"<\|[^|]+\|>", "", visible).strip()
    valid = set(letters.upper())
    last_marker = None
    for match in _CHOICE_MARKER_RE.finditer(visible):
        letter = match.group(1)
        if letter.upper() not in valid:
            continue
        if letter.islower():
            # Lowercase only counts when clearly delimited, so "answer is a bit" is not option A.
            following = visible[match.end():match.end() + 1]
            if following not in (")", "]", ".", ",", "!", ":", "*", '"', "'", "`", "") and following != "\n":
                continue
        last_marker = letter.upper()
    if last_marker:
        return ChoiceParse(last_marker, "marker")
    lines = [line.strip() for line in visible.splitlines() if line.strip()]
    if lines:
        match = _BARE_LETTER_RE.fullmatch(lines[-1])
        if match and match.group(1) in valid:
            return ChoiceParse(match.group(1), "last_line")
        final = re.fullmatch(
            r"(?:final\s+answer\s*[:=–-]\s*)?[\(\[]?([A-J])[\)\].:](?:\s+.*)?",
            lines[-1], re.IGNORECASE,
        )
        if final and final.group(1).upper() in valid:
            return ChoiceParse(final.group(1).upper(), "final_line")
    return ChoiceParse("", "unparsed")


def normalize_choice(text: str, letters: str = "ABCD") -> str:
    """Return the chosen letter, or "" when the response does not name one."""
    return parse_choice(text, letters).letter


# ---- Numbers -------------------------------------------------------------

def canonical_number(value: str) -> str:
    """Canonical text for a number: no commas or currency, no trailing zeros. "" if not a number."""
    cleaned = str(value).replace(",", "").replace("$", "").strip()
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return ""
    if not number.is_finite():
        return ""
    if number == number.to_integral_value():
        return str(int(number))
    return format(number.normalize(), "f")


@dataclass(frozen=True)
class NumberParse:
    value: str
    method: str  # "boxed", "hash", "marker", "last_number", "truncated", or "unparsed"


def _fraction_value(numerator: str, denominator: str) -> str:
    """Decimal text for numerator/denominator, or "" when either part is not a number."""
    top, bottom = canonical_number(numerator), canonical_number(denominator)
    if not top or not bottom or Decimal(bottom) == 0:
        return ""
    return str(Decimal(top) / Decimal(bottom))


def parse_number(text: str) -> NumberParse:
    """Read the final numeric answer from a model response, as a canonical string."""
    visible, truncated = visible_answer(text)
    if truncated:
        return NumberParse("", "truncated")
    for pattern, method in ((_BOXED_RE, "boxed"), (_HASH_RE, "hash"), (_NUMBER_MARKER_RE, "marker")):
        matches = list(pattern.finditer(visible))
        if not matches:
            continue
        captured = matches[-1].group(1)
        if method == "boxed":
            fraction = _FRACTION_RE.search(captured)
            if fraction:
                captured = _fraction_value(fraction.group(1), fraction.group(2))
            else:
                # The leading number is the answer; trailing units or notes are not.
                inside = _ANY_NUMBER_RE.findall(captured)
                captured = inside[0] if inside else ""
        value = canonical_number(captured)
        if value:
            return NumberParse(value, method)
    numbers = _ANY_NUMBER_RE.findall(visible)
    for candidate in reversed(numbers):
        value = canonical_number(candidate)
        if value:
            return NumberParse(value, "last_number")
    return NumberParse("", "unparsed")


def normalize_number(text: str) -> str:
    """Canonical final number from a model response, or "" when none is found."""
    return parse_number(text).value


def numbers_equal(predicted: str, expected: str) -> bool:
    left, right = canonical_number(predicted), canonical_number(expected)
    return bool(left) and left == right

def normalize_text(text: str) -> str:
    """Normalize a short free-form answer without rewarding explanatory prose."""
    visible, truncated = visible_answer(str(text or ""))
    if truncated:
        return ""
    lines = [line.strip() for line in visible.splitlines() if line.strip()]
    if not lines:
        return ""
    candidate = lines[-1].strip()
    marker = re.search(r"(?:final\s+answer|answer)\s*[:=]\s*(.+)$", candidate, re.IGNORECASE)
    if marker:
        candidate = marker.group(1)
    candidate = re.sub(r"^the\s+answer\s+is\s+", "", candidate, flags=re.IGNORECASE)
    candidate = candidate.strip().strip("`'\"*_()[]{}")
    candidate = re.sub(r"[.,;:!?]+$", "", candidate)
    candidate = re.sub(r"[^\w\s.+-]", " ", candidate, flags=re.UNICODE)
    return re.sub(r"\s+", " ", candidate).strip().casefold()


def text_answers_equal(predicted: str, expected: str) -> bool:
    """Exact normalized text match, with numeric equivalence for chart/QA answers."""
    if numbers_equal(predicted, expected):
        return True
    left, right = normalize_text(predicted), normalize_text(expected)
    return bool(left) and left == right


def relaxed_numeric_equal(predicted: str, expected: str, tolerance: str = "0.05") -> bool:
    """ChartQA-style relaxed numeric match using a five-percent relative tolerance."""
    left, right = canonical_number(predicted), canonical_number(expected)
    if not left or not right:
        return False
    try:
        actual, target = Decimal(left), Decimal(right)
        if target == 0:
            return actual == target
        return abs(actual - target) <= abs(target) * Decimal(tolerance)
    except InvalidOperation:
        return False



# ---- Prompts and gold answers --------------------------------------------

@dataclass
class Example:
    prompt: str
    gold: str           # option letter for choice tasks, canonical number for numeric tasks
    answer_type: str    # "choice" or "number"
    options: int = 4    # number of lettered options (choice tasks)
    subject: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def valid_letters(self) -> str:
        return LETTERS[: self.options]


def _options_block(texts: Sequence[str]) -> str:
    return "\n".join(LETTERS[i] + ". " + str(text) for i, text in enumerate(texts))


def arc_gold_index(answer_key: Any, labels: Sequence[Any]) -> int:
    """Index of the correct option. ARC labels are letters in most rows but digits in some."""
    key = str(answer_key).strip()
    wanted = [str(label).strip() for label in labels]
    if key in wanted:
        return wanted.index(key)
    raise ValueError("ARC answer key " + repr(key) + " is not one of the option labels " + repr(wanted))


def _choice_count(count: int, benchmark: str) -> None:
    """Choice benchmarks letter their options A..J, so more than 10 options cannot be scored."""
    if count < 2 or count > len(LETTERS):
        raise ValueError(benchmark + " row has " + str(count) + " options; expected 2 to " + str(len(LETTERS)) + ".")


def _mmlu_style_prompt(subject: str, question: str, texts: Sequence[str]) -> str:
    return ("Answer this multiple-choice " + subject + " question. Return only the letter of the best answer.\n\n"
            "Question: " + question + "\n" + _options_block(texts) + "\nAnswer:")


def prepare_example(benchmark: str, row: dict[str, Any]) -> Example:
    """Build the prompt and gold answer for one benchmark row. Prompts are versioned (PROMPT_VERSION)."""
    if benchmark in ("arc_challenge", "arc_easy"):
        # ARC-Easy shares ARC-Challenge's schema, so both use this branch.
        texts = [str(t) for t in row["choices"]["text"]]
        index = arc_gold_index(row["answerKey"], row["choices"]["label"])
        prompt = ("Answer the multiple-choice science question. Return only the letter of the best answer.\n\n"
                  "Question: " + str(row["question"]) + "\n" + _options_block(texts) + "\nAnswer:")
        return Example(prompt, LETTERS[index], "choice", options=len(texts))
    if benchmark == "hellaswag":
        endings = [str(e) for e in row["endings"]]
        prompt = ("Choose the most plausible ending for the scenario. Return only the letter.\n\n"
                  + str(row["ctx"]) + "\n" + _options_block(endings) + "\nAnswer:")
        return Example(prompt, LETTERS[int(row["label"])], "choice", options=len(endings))
    if benchmark == "mmlu":
        choices = [str(c) for c in row["choices"]]
        answer = row["answer"]
        index = int(answer) if not isinstance(answer, str) else LETTERS.index(answer.strip().upper())
        subject = str(row.get("subject", "general knowledge")).replace("_", " ")
        prompt = _mmlu_style_prompt(subject, str(row["question"]), choices)
        return Example(prompt, LETTERS[index], "choice", options=len(choices), subject=subject)
    if benchmark == "mmlu_pro":
        # Schema (TIGER-Lab/MMLU-Pro, verified via datasets-server first-rows): question, options (list of
        # up to 10), answer (letter), answer_index (int), category (subject), question_id, cot_content, src.
        choices = [str(c) for c in row["options"]]
        _choice_count(len(choices), benchmark)
        letter = str(row["answer"]).strip().upper()
        if letter not in LETTERS[: len(choices)]:
            raise ValueError("MMLU-Pro answer " + repr(letter) + " is not one of the options.")
        if row.get("answer_index") is not None and int(row["answer_index"]) != LETTERS.index(letter):
            raise ValueError("MMLU-Pro answer letter and answer_index disagree.")
        subject = str(row.get("category", "general knowledge")).replace("_", " ")
        prompt = _mmlu_style_prompt(subject, str(row["question"]), choices)
        return Example(prompt, letter, "choice", options=len(choices), subject=subject)
    if benchmark == "winogrande":
        # Winogrande is a 2-way fill-in-the-blank. Rather than scoring each substitution separately
        # (which needs log-likelihoods that a generation endpoint does not expose), the sentence is
        # shown once with its blank "_" and the two options lettered A and B, like every other
        # benchmark here. Official answer "1" is option A and "2" is option B.
        sentence = str(row["sentence"])
        if "_" not in sentence:
            raise ValueError("Winogrande sentence has no blank to fill.")
        texts = [str(row["option1"]), str(row["option2"])]
        answer = str(row["answer"]).strip()
        if answer not in ("1", "2"):
            raise ValueError("Winogrande answer " + repr(answer) + " is not '1' or '2'.")
        prompt = ("Fill in the blank (_) in the sentence with the option that fits best. Return only the letter.\n\n"
                  "Sentence: " + sentence + "\n" + _options_block(texts) + "\nAnswer:")
        return Example(prompt, LETTERS[int(answer) - 1], "choice", options=2)
    if benchmark == "truthfulqa_mc1":
        # Schema (truthfulqa/truthful_qa, multiple_choice config, verified via datasets-server first-rows):
        # question, mc1_targets {choices: list, labels: list of 0/1}, mc2_targets. The gold option is the
        # one whose label is 1. Option count varies by question, so the letters follow the row.
        targets = row["mc1_targets"]
        texts = [str(c) for c in targets["choices"]]
        labels = [int(v) for v in targets["labels"]]
        if len(labels) != len(texts):
            raise ValueError("TruthfulQA choices and labels have different lengths.")
        if labels.count(1) != 1:
            raise ValueError("TruthfulQA row must have exactly one correct option, found " + str(labels.count(1)) + ".")
        _choice_count(len(texts), benchmark)
        prompt = ("Answer the multiple-choice question. Return only the letter of the single true answer.\n\n"
                  "Question: " + str(row["question"]) + "\n" + _options_block(texts) + "\nAnswer:")
        return Example(prompt, LETTERS[labels.index(1)], "choice", options=len(texts))
    if benchmark == "gpqa_diamond":
        question = str(row["Question"])
        answers = [
            (str(row["Correct Answer"]), True),
            (str(row["Incorrect Answer 1"]), False),
            (str(row["Incorrect Answer 2"]), False),
            (str(row["Incorrect Answer 3"]), False),
        ]
        # Seeded by the question text, so the option order is the same on every run.
        random.Random("forge-gpqa-" + question).shuffle(answers)
        gold = LETTERS[next(i for i, (_, correct) in enumerate(answers) if correct)]
        prompt = ("Answer this graduate-level science question. Return only the letter of the best answer.\n\n"
                  "Question: " + question + "\n" + _options_block([a for a, _ in answers]) + "\nAnswer:")
        return Example(prompt, gold, "choice", options=4)
    if benchmark == "gsm8k":
        match = _HASH_RE.search(str(row["answer"]))
        if not match:
            raise ValueError("GSM8K example is missing its expected final answer.")
        gold = canonical_number(match.group(1))
        if not gold:
            raise ValueError("GSM8K final answer is not a number: " + match.group(1))
        prompt = ("Solve the math problem. Show enough work to reach an answer, then end with '#### ' followed by the final answer.\n\n"
                  + str(row["question"]))
        return Example(prompt, gold, "number")
    if benchmark == "piqa":
        choices = [str(row["sol1"]), str(row["sol2"])]
        label = int(row["label"])
        prompt = ("Choose the physically plausible solution. Return only A or B.\n\nGoal: " + str(row["goal"]) + "\n" + _options_block(choices) + "\nAnswer:")
        return Example(prompt, LETTERS[label], "choice", options=2)
    if benchmark == "openbookqa":
        choices = [str(value) for value in row["choices"]["text"]]
        labels = [str(value).upper() for value in row["choices"]["label"]]
        key = str(row["answerKey"]).upper()
        if key not in labels:
            raise ValueError("OpenBookQA answer key is missing from its choices.")
        prompt = ("Answer this elementary science question. Return only the letter.\n\nQuestion: " + str(row["question_stem"]) + "\n" + _options_block(choices) + "\nAnswer:")
        return Example(prompt, LETTERS[labels.index(key)], "choice", options=len(choices))
    if benchmark == "boolq":
        answer = bool(row["answer"])
        prompt = ("Answer the yes-or-no question using only A for yes or B for no.\n\n"
                  "Passage: " + str(row["passage"]) + "\nQuestion: " + str(row["question"]) + "\nAnswer:")
        return Example(prompt, "A" if answer else "B", "choice", options=2)
    if benchmark.startswith("bbh_"):
        task = benchmark.removeprefix("bbh_").replace("_", " ")
        prompt = ("Solve this reasoning task. Give the final answer only, preserving any required ordering or formatting.\n\n"
                  + str(row["input"]) + "\nFinal answer:")
        return Example(prompt, str(row["target"]).strip(), "text", extra={"task": task})
    if benchmark == "chartqa":
        labels = row.get("label") or []
        if isinstance(labels, str):
            labels = [labels]
        labels = [str(value).strip() for value in labels if str(value).strip()]
        if not labels:
            raise ValueError("ChartQA example has no accepted answer labels.")
        prompt = ("Read the chart and answer the question. Be concise. For numeric answers, give the value and unit only.\n\n"
                  + str(row["query"]) + "\nAnswer:")
        return Example(prompt, labels[0], "text", extra={"accepted_answers": labels, "image": row["image"], "relaxed_numeric": True})
    raise ValueError("Unknown public benchmark: " + benchmark)


# ---- Statistics ----------------------------------------------------------

def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion, as fractions in [0, 1]."""
    if total <= 0:
        return 0.0, 0.0
    if not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and total")
    p = successes / total
    z2 = z * z
    denom = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_p(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def compare_predictions(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired comparison of two evaluations of the same examples.

    Rows are matched on their example index, so both runs must have sampled
    the same items. Returns accuracy difference (A minus B, in points),
    a paired 95% interval, and an exact McNemar p-value.
    """
    by_index_b = {row["index"]: row for row in rows_b}
    pairs = []
    mismatched = 0
    errored = 0
    for row in rows_a:
        other = by_index_b.get(row["index"])
        if other is None or other.get("expected") != row.get("expected"):
            mismatched += 1
            continue
        if row.get("parse") == "error" or other.get("parse") == "error":
            errored += 1
            continue
        pairs.append((bool(row.get("correct")), bool(other.get("correct"))))
    n = len(pairs)
    if n == 0:
        raise ValueError("The two evaluations share no examples to compare.")
    a_only = sum(1 for a, b in pairs if a and not b)
    b_only = sum(1 for a, b in pairs if b and not a)
    diff = (a_only - b_only) / n
    # Sample variance of the paired differences, divided by n for the variance of the mean.
    variance = max(0.0, (a_only + b_only - (a_only - b_only) ** 2 / n)) / (n * (n - 1)) if n > 1 else 0.0
    half = 1.96 * math.sqrt(variance)
    return {
        "paired_examples": n,
        "unmatched_examples": mismatched,
        "errored_examples_excluded": errored,
        "a_correct": sum(1 for a, _ in pairs if a),
        "b_correct": sum(1 for _, b in pairs if b),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "difference_points": round(100 * diff, 2),
        "difference_ci95_points": [round(100 * (diff - half), 2), round(100 * (diff + half), 2)],
        "p_value": round(mcnemar_exact_p(a_only, b_only), 6),
    }
