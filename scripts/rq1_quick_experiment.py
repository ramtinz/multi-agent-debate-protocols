import argparse
import csv
import json
import math
import random
import re
import statistics
from collections import defaultdict
from datetime import datetime
import time
from pathlib import Path

import requests

GENERATION_MODEL = "llama3.2"
JUDGE_MODEL = "mistral:latest"  # Keep judge disjoint from speaker models to reduce same-model bias
OLLAMA_URL = "http://localhost:11434/api/generate"
PROMPT_CACHE = {}

# ── Global telemetry accumulators (reset per run_condition call) ─────────────
_TELEM_LOCK = None  # populated on first use; not needed for single-thread
_call_tokens: list[int] = []   # prompt+eval tokens per LLM call
_call_latency_ms: list[float] = []  # wall-clock ms per LLM call
_judge_call_tokens: list[int] = []
_judge_call_latency_ms: list[float] = []
PHILOSOPHERS = [
    {
        "name": "Agent A",
        "core_lens": "Pragmatic Outcomes",
        "directive": "Evaluate practical consequences and medium-term macro spillovers.",
    },
    {
        "name": "Agent B",
        "core_lens": "Strategic Dynamics",
        "directive": "Analyze power shifts, disruption risks, and strategic adaptation.",
    },
    {
        "name": "Agent C",
        "core_lens": "Institutional Stability",
        "directive": "Assess social coordination, institutional stability, and policy credibility.",
    },
]
STANCE_WORDS = ["agree", "disagree", "challenge", "support"]
CHANNEL_KEYWORDS = [
    "inflation",
    "demand",
    "supply",
    "labor",
    "wage",
    "credit",
    "rates",
    "policy",
    "expectations",
    "cost",
]
DEFAULT_CONDITIONS = ["within_round", "cross_round", "rank_adaptive_cross_round"]


def weighted_random_order(philosophers: list[dict], quality_by_name: dict[str, float], rng: random.Random, temperature: float = 0.35) -> list[dict]:
    """Sample a quality-biased random speaking order without replacement.

    Higher-quality agents are more likely (not guaranteed) to speak earlier,
    preserving rank-adaptive pressure while avoiding deterministic order lock-in.
    """
    remaining = list(philosophers)
    order: list[dict] = []
    tau = max(1e-3, float(temperature))

    while remaining:
        weights = []
        for p in remaining:
            q = max(0.0, min(1.0, float(quality_by_name.get(p["name"], 0.5))))
            weights.append(math.exp(q / tau))

        total = sum(weights)
        if total <= 0.0:
            pick_idx = rng.randrange(len(remaining))
        else:
            r = rng.random() * total
            acc = 0.0
            pick_idx = 0
            for i, w in enumerate(weights):
                acc += w
                if r <= acc:
                    pick_idx = i
                    break

        order.append(remaining.pop(pick_idx))

    return order


def parse_philosopher_models(spec: str, default_model: str) -> dict:
    mapping = {p["name"]: default_model for p in PHILOSOPHERS}
    if not spec:
        return mapping

    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                "Invalid --philosopher-models entry. Expected format: "
                "Agent A=llama3.2,Agent B=qwen2.5:3b,Agent C=gpt-oss:20b"
            )
        name, model_name = item.split("=", 1)
        name = name.strip()
        model_name = model_name.strip()
        if name not in mapping:
            raise ValueError(f"Unknown philosopher in --philosopher-models: {name}")
        if not model_name:
            raise ValueError(f"Missing model for philosopher: {name}")
        mapping[name] = model_name
    return mapping


def validate_model_configuration(philosopher_models: dict, judge_model: str, allow_judge_speaker_overlap: bool) -> None:
    speaker_models = list(philosopher_models.values())
    if judge_model in speaker_models and not allow_judge_speaker_overlap:
        raise ValueError(
            "Judge model overlaps with a speaking model. This introduces same-model evaluation bias. "
            "Choose a judge model not used by any philosopher, or pass --allow-judge-speaker-overlap to override."
        )


def ask_llm(
    prompt: str,
    model: str,
    temperature: float,
    *,
    is_judge: bool = False,
) -> str:
    """Call Ollama and record per-call token counts and wall-clock latency.

    Token and latency telemetry is appended to the module-level lists
    ``_call_tokens`` / ``_call_latency_ms`` (generation calls) or
    ``_judge_call_tokens`` / ``_judge_call_latency_ms`` (judge calls).
    These lists are reset at the start of each ``run_condition`` call.
    Cache hits are counted as zero tokens / zero latency (cache flag is
    preserved so callers see the correct cached response).
    """
    cache_key = (model, temperature, prompt)
    if cache_key in PROMPT_CACHE:
        # Cache hit: zero additional cost/latency
        if is_judge:
            _judge_call_tokens.append(0)
            _judge_call_latency_ms.append(0.0)
        else:
            _call_tokens.append(0)
            _call_latency_ms.append(0.0)
        return PROMPT_CACHE[cache_key]

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            # Responses are constrained to exactly two short lines; cap generation
            # length to reduce latency without changing the task definition.
            "num_predict": 120,
        },
    }
    t0 = time.monotonic()
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    latency_ms = (time.monotonic() - t0) * 1000.0
    r.raise_for_status()
    body = r.json()
    response = body.get("response", "").strip()

    # Ollama non-streaming responses include prompt_eval_count + eval_count
    prompt_tokens = body.get("prompt_eval_count", 0) or 0
    eval_tokens = body.get("eval_count", 0) or 0
    total_tokens = int(prompt_tokens) + int(eval_tokens)

    if is_judge:
        _judge_call_tokens.append(total_tokens)
        _judge_call_latency_ms.append(latency_ms)
    else:
        _call_tokens.append(total_tokens)
        _call_latency_ms.append(latency_ms)

    PROMPT_CACHE[cache_key] = response
    return response


def normalize_prompt(date: str, event: str) -> str:
    # Intentionally no hindsight labels such as "relation confirmed"
    return (
        f"Date: {date}. Event: {event}\n"
        "Task: Estimate the expected 12-month change in US sticky core inflation "
        "(percentage points) and provide reasoning constrained to plausible macro channels "
        "(demand, supply, labor, credit, policy expectations)."
    )


def build_prompt(
    philosopher: dict,
    normalized_event: str,
    condition: str,
    round_num: int,
    peer_context: list,
    self_previous: dict | None = None,
    peer_feedback_to_self: list[str] | None = None,
) -> str:
    name = philosopher["name"]
    lens = philosopher["core_lens"]
    directive = philosopher["directive"]

    base = (
        f"You are {name}, using {lens}.\n"
        f"Directive: {directive}\n\n"
        f"{normalized_event}\n"
        f"Round: {round_num}\n"
        "Output exactly 2 lines:\n"
        "Analysis: <1-2 sentences>\n"
        "Impact: <signed percentage, e.g., +0.4%>\n"
    )

    if condition == "no_interaction":
        return base + "Do not reference peers."

    if condition == "within_round":
        if not peer_context:
            return base + "Opening in this round. Do not reference peers."
        peer_list = ", ".join([p["name"] for p in peer_context])
        peer_text = "\n".join([f"- {p['name']}: {p['analysis']}" for p in peer_context])
        return (
            base
            + f"Earlier same-round peers: {peer_list}\n{peer_text}\n"
            + "In Analysis, explicitly reference at least one peer by name and include one stance word: "
            + ", ".join(STANCE_WORDS)
            + "."
        )

    if condition in {"cross_round", "rank_adaptive_cross_round"}:
        if round_num == 1 or not peer_context:
            return base + "Opening in this round. Do not reference peers."
        peer_list = ", ".join([p["name"] for p in peer_context])
        peer_text = "\n".join([f"- {p['name']}: {p['analysis']}" for p in peer_context])
        memory_bits = []
        if self_previous and self_previous.get("analysis"):
            memory_bits.append(
                f"Your previous-round statement: {self_previous['analysis']}"
            )
        if peer_feedback_to_self:
            memory_bits.append(
                "Previous-round peer comments that explicitly referenced you:\n"
                + "\n".join([f"- {x}" for x in peer_feedback_to_self])
            )
        memory_text = ("\n" + "\n".join(memory_bits) + "\n") if memory_bits else ""
        return (
            base
            + f"Previous-round peers: {peer_list}\n{peer_text}\n"
            + memory_text
            + "In Analysis, explicitly reference at least one peer by name and include one stance word: "
            + ", ".join(STANCE_WORDS)
            + "."
        )

    raise ValueError(f"Unknown condition: {condition}")


def extract_analysis(response: str) -> str:
    for line in response.splitlines():
        if line.strip().lower().startswith("analysis:"):
            return line.split(":", 1)[1].strip()
    return response.strip().splitlines()[0] if response.strip() else ""


def parse_impact(response: str):
    for line in response.splitlines():
        if line.strip().lower().startswith("impact:"):
            nums = re.findall(r"[-+]?\d*\.?\d+", line)
            if nums:
                try:
                    return float(nums[0])
                except ValueError:
                    return None
    nums = re.findall(r"[-+]?\d*\.?\d+\s*%", response)
    if nums:
        try:
            return float(re.findall(r"[-+]?\d*\.?\d+", nums[0])[0])
        except ValueError:
            return None
    return None


def token_set(text: str) -> set:
    return set(re.findall(r"\b[a-z]{3,}\b", text.lower()))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 1.0


def has_peer_engagement(text: str, peer_names: list) -> bool:
    lower = text.lower()
    has_name = any(p.lower() in lower for p in peer_names)
    has_stance = any(w in lower for w in STANCE_WORDS)
    return has_name and has_stance


def trimf(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b != a else 0.0
    return (c - x) / (c - b) if c != b else 0.0


def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a) if b != a else 0.0
    return (d - x) / (d - c) if d != c else 0.0


def fuzzy_quality_index(engagement_rate, peer_reference_rate, argument_diversity, impact_std, quality_mean) -> float:
    """Fuzzy composite index in [0, 100] for debate quality.

    Rule intent:
    - High engagement + high quality + low dispersion => high debate quality
    - Medium engagement + medium diversity + medium quality => medium quality
    - Low engagement/peer reference or low quality => low quality
    """
    # Memberships for engagement and references (higher is better)
    mu_eng_low = trapmf(engagement_rate, 0.0, 0.0, 0.2, 0.5)
    mu_eng_med = trimf(engagement_rate, 0.3, 0.6, 0.85)
    mu_eng_high = trapmf(engagement_rate, 0.65, 0.8, 1.0, 1.0)

    mu_ref_low = trapmf(peer_reference_rate, 0.0, 0.0, 0.15, 0.4)
    mu_ref_med = trimf(peer_reference_rate, 0.25, 0.5, 0.75)
    mu_ref_high = trapmf(peer_reference_rate, 0.55, 0.75, 1.0, 1.0)

    # Diversity is best in a moderate range (too low=groupthink, too high=drift)
    mu_div_low = trapmf(argument_diversity, 0.0, 0.0, 0.45, 0.58)
    mu_div_mid = trimf(argument_diversity, 0.52, 0.68, 0.82)
    mu_div_high = trapmf(argument_diversity, 0.74, 0.86, 1.0, 1.0)

    # Lower dispersion in final impact estimates means stronger convergence
    mu_std_low = trapmf(impact_std, 0.0, 0.0, 0.08, 0.16)
    mu_std_med = trimf(impact_std, 0.08, 0.18, 0.30)
    mu_std_high = trapmf(impact_std, 0.22, 0.35, 1.0, 1.0)

    # Turn quality already normalised to [0,1] by the caller
    q_norm = max(0.0, min(1.0, quality_mean))
    mu_q_low = trapmf(q_norm, 0.0, 0.0, 0.25, 0.5)
    mu_q_med = trimf(q_norm, 0.35, 0.6, 0.82)
    mu_q_high = trapmf(q_norm, 0.7, 0.85, 1.0, 1.0)

    # Rules (Mamdani-style min/max)
    r_high_1 = min(mu_eng_high, mu_ref_high, mu_q_high, mu_std_low)
    r_high_2 = min(mu_eng_high, mu_div_mid, mu_q_high)
    mu_out_high = max(r_high_1, r_high_2)

    r_med_1 = min(mu_eng_med, mu_ref_med, mu_div_mid, mu_q_med)
    r_med_2 = min(mu_eng_high, mu_std_med)
    r_med_3 = min(mu_ref_high, mu_div_high)  # diverse but less convergent
    mu_out_med = max(r_med_1, r_med_2, r_med_3)

    r_low_1 = max(mu_eng_low, mu_ref_low)
    r_low_2 = max(mu_q_low, mu_std_high)
    r_low_3 = min(mu_div_low, mu_eng_low)
    mu_out_low = max(r_low_1, r_low_2, r_low_3)

    # Defuzzification by weighted average of singleton consequents; normalised to [0,1]
    w_low, w_med, w_high = 25.0, 60.0, 85.0
    denom = mu_out_low + mu_out_med + mu_out_high
    if denom <= 1e-9:
        return 0.417  # ≈ (50 − 25) / 60 fallback
    raw = (mu_out_low * w_low + mu_out_med * w_med + mu_out_high * w_high) / denom
    return max(0.0, min(1.0, (raw - 25.0) / 60.0))


def argument_quality_score(response: str, analysis: str, impact, peer_names: list, require_peer: bool) -> float:
    """Heuristic quality score used only for adaptive speaking-order experiments."""
    text = (response or "").lower()
    analysis_text = (analysis or "").lower()

    score = 0.0

    # Format quality
    if "analysis:" in text:
        score += 1.0
    if "impact:" in text and impact is not None:
        score += 1.0

    # Brevity/coherence proxy
    words = re.findall(r"\b\w+\b", analysis_text)
    if 18 <= len(words) <= 70:
        score += 1.0

    # Economic channel grounding
    channel_hits = sum(1 for k in CHANNEL_KEYWORDS if k in analysis_text)
    score += min(2.0, channel_hits * 0.5)

    # Engagement requirement quality
    if require_peer:
        score += 2.0 if has_peer_engagement(response, peer_names) else 0.0

    # Penalize suspiciously extreme values
    if impact is not None and abs(float(impact)) > 5.0:
        score -= 0.5

    return score


def judge_quality_score(response: str, event_text: str, philosopher_name: str, judge_model: str, judge_temperature: float) -> float:
    """Prompted LLM-as-a-Judge score in [0,1], following Zheng et al. (2023) MT-Bench methodology.

    Uses a Likert-style 1–5 rubric prompt with [RESULT] <score> output format.
    Mapping: score s → (s − 1) / 4  gives 1→0.0, 3→0.5, 5→1.0 (no offset).
    The judge model (mistral) differs from the generation model (llama3.2),
    which mitigates self-enhancement bias.
    """
    prompt = (
        "###Task Description:\n"
        "Evaluate the quality of a debate turn using the rubric below. "
        "Write a brief feedback, then give an integer score from 1 to 5.\n"
        "Output format: Feedback: <feedback> [RESULT] <score>\n\n"
        f"###Event:\n{event_text}\n\n"
        f"###Speaker:\n{philosopher_name}\n\n"
        f"###Response to evaluate:\n{response}\n\n"
        "###Score Rubric:\n"
        "[Debate Turn Quality: clarity, relevance to the event, reasoning depth, and groundedness]\n"
        "Score 1: Vague, off-topic, or contains no relevant reasoning.\n"
        "Score 2: Superficial engagement with minor relevance.\n"
        "Score 3: Adequate reasoning with some relevant points.\n"
        "Score 4: Clear, relevant, and well-reasoned argument.\n"
        "Score 5: Exceptionally clear, deeply grounded, and insightful.\n\n"
        "###Feedback:"
    )
    try:
        out = ask_llm(prompt, model=judge_model, temperature=judge_temperature, is_judge=True)
        # Prometheus standard: [RESULT] N
        m = re.search(r"\[RESULT\]\s*(\d+)", out, flags=re.IGNORECASE)
        if not m:
            # Fallback: last integer in 1–5 range
            nums = re.findall(r"\b([1-5])\b", out)
            if not nums:
                return 0.5  # neutral fallback
            score_5 = float(nums[-1])
        else:
            score_5 = float(m.group(1))
        score_5 = max(1.0, min(5.0, score_5))
        return (score_5 - 1.0) / 4.0  # [1,5] → [0,1]
    except Exception:
        return 0.5  # neutral fallback


def select_response_with_judge(
    prompt: str,
    model: str,
    temperature: float,
    event_text: str,
    philosopher_name: str,
    judge_model: str,
    judge_temperature: float,
    n_candidates: int,
):
    """Minimal RLAIF-style inference-time reranking.

    Generate multiple responses from the same policy and keep the candidate with
    the highest AI-judge score.
    """
    n = max(1, int(n_candidates))
    best_response = ""
    best_score = -1.0

    for i in range(n):
        t = min(1.0, max(0.0, temperature + (i - (n - 1) / 2.0) * 0.15))
        resp = ask_llm(prompt, model=model, temperature=t)
        score = judge_quality_score(
            response=resp,
            event_text=event_text,
            philosopher_name=philosopher_name,
            judge_model=judge_model,
            judge_temperature=judge_temperature,
        )
        if score > best_score:
            best_score = score
            best_response = resp

    return best_response, max(0.0, min(1.0, best_score))


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=123):
    if not values:
        return (None, None)
    rng = random.Random(seed)
    boots = []
    n = len(values)
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        boots.append(statistics.fmean(sample))
    boots.sort()
    lo = boots[int((alpha / 2) * len(boots))]
    hi = boots[int((1 - alpha / 2) * len(boots)) - 1]
    return lo, hi


def permutation_paired_test(x, y, n_perm=10000, seed=42):
    # two-sided paired permutation test on mean difference
    if len(x) != len(y):
        raise ValueError("x and y must have same length")
    if len(x) == 0:
        return None
    diffs = [a - b for a, b in zip(x, y)]
    obs = abs(statistics.fmean(diffs))
    rng = random.Random(seed)
    count = 0
    for _ in range(n_perm):
        signed = [d if rng.random() < 0.5 else -d for d in diffs]
        if abs(statistics.fmean(signed)) >= obs:
            count += 1
    return (count + 1) / (n_perm + 1)


def cohens_d_paired(x, y):
    diffs = [a - b for a, b in zip(x, y)]
    if len(diffs) < 2:
        return None
    sd = statistics.stdev(diffs)
    if sd < 1e-9:
        return 0.0
    return statistics.fmean(diffs) / sd


def classify_relation(text: str) -> str:
    t = (text or "").lower()
    if t.startswith("yes"):
        return "yes"
    if t.startswith("no"):
        return "no"
    return "indirect_or_other"


# ── Identity masking ──────────────────────────────────────────────────────────

def make_identity_mask(philosophers: list[dict], rng: random.Random) -> dict[str, str]:
    """Return a mapping from real agent names to anonymised labels (Analyst-1, etc.)

    Labels are shuffled so the mapping is not deterministic across events.
    """
    labels = [f"Analyst-{i + 1}" for i in range(len(philosophers))]
    rng.shuffle(labels)
    return {p["name"]: label for p, label in zip(philosophers, labels)}


def apply_identity_mask(text: str, mask: dict[str, str]) -> str:
    """Replace all occurrences of real agent names with their masked labels."""
    for real, anon in mask.items():
        text = text.replace(real, anon)
    return text


# ── Telemetry helpers ─────────────────────────────────────────────────────────

def _reset_telemetry() -> None:
    """Clear module-level telemetry lists before each run_condition call."""
    global _call_tokens, _call_latency_ms, _judge_call_tokens, _judge_call_latency_ms
    _call_tokens = []
    _call_latency_ms = []
    _judge_call_tokens = []
    _judge_call_latency_ms = []


def _snapshot_telemetry() -> dict:
    """Return a summary of token/latency telemetry accumulated since last reset."""
    gen_calls = len(_call_tokens)
    judge_calls = len(_judge_call_tokens)
    return {
        "gen_calls": gen_calls,
        "gen_tokens_total": sum(_call_tokens),
        "gen_tokens_mean": (sum(_call_tokens) / gen_calls) if gen_calls else 0.0,
        "gen_latency_ms_total": sum(_call_latency_ms),
        "gen_latency_ms_mean": (sum(_call_latency_ms) / gen_calls) if gen_calls else 0.0,
        "judge_calls": judge_calls,
        "judge_tokens_total": sum(_judge_call_tokens),
        "judge_latency_ms_total": sum(_judge_call_latency_ms),
        "total_calls": gen_calls + judge_calls,
        "total_tokens": sum(_call_tokens) + sum(_judge_call_tokens),
        "total_latency_ms": sum(_call_latency_ms) + sum(_judge_call_latency_ms),
    }


# ── Router protocol ───────────────────────────────────────────────────────────

_ROUTER_ROUTING_MAP = {1: "within_round", 2: "cross_round", 3: "rank_adaptive_cross_round"}


def route_event_to_protocol(
    event_text: str,
    judge_model: str,
    judge_temperature: float,
) -> str:
    """Use the judge LLM to classify event complexity and pick a debate protocol.

    Returns one of: "within_round", "cross_round", "rank_adaptive_cross_round".

    Complexity rubric
    -----------------
    1 – Routine/low-complexity: a single, well-understood transmission channel;
        local or idiosyncratic event; limited macro spillover.
        → within_round (lightweight, same-round peer reaction)
    2 – Moderate complexity: two or more interacting channels; some institutional
        uncertainty; spillover plausible but not dominant.
        → cross_round (iterated deliberation without adaptive silencing)
    3 – High complexity: multiple non-linear channels; structural regime change;
        global transmission; high disagreement risk.
        → rank_adaptive_cross_round (full adaptive protocol with silencing)
    """
    prompt = (
        "###Task: Event Complexity Rating\n"
        "Rate the macro-economic complexity of the following event on a 1-3 scale.\n\n"
        "Rubric:\n"
        "1 = Routine / low-complexity (single channel, local scope, limited spillover)\n"
        "2 = Moderate complexity (multiple channels, institutional uncertainty)\n"
        "3 = High complexity (non-linear channels, structural change, global transmission)\n\n"
        f"Event: {event_text}\n\n"
        "Output exactly: [COMPLEXITY] <1|2|3>"
    )
    try:
        out = ask_llm(prompt, model=judge_model, temperature=judge_temperature, is_judge=True)
        m = re.search(r"\[COMPLEXITY\]\s*([123])", out, flags=re.IGNORECASE)
        if m:
            level = int(m.group(1))
        else:
            nums = re.findall(r"\b([123])\b", out)
            level = int(nums[0]) if nums else 2  # default to moderate
    except Exception:
        level = 2
    level = max(1, min(3, level))
    return _ROUTER_ROUTING_MAP[level]


def run_condition_router(
    event_row,
    rounds: int,
    temperature: float,
    model: str,
    seed: int,
    silence_threshold: float = 0.0,
    judge_model: str = JUDGE_MODEL,
    judge_temperature: float = 0.2,
    rlaif_candidates: int = 1,
    rank_adaptive_drop_lowest: int = 1,
    rank_adaptive_order_temperature: float = 0.35,
    philosopher_models: dict | None = None,
    identity_masked: bool = False,
    ablation_no_judge_reranking: bool = False,
    ablation_random_silencing: bool = False,
) -> dict:
    """Router protocol: classify event complexity, dispatch to the appropriate base protocol.

    The routing decision (and selected sub-protocol name) is stored in the result
    under the key ``router_selected_protocol``.
    """
    selected_protocol = route_event_to_protocol(
        event_text=event_row["Major World Event"],
        judge_model=judge_model,
        judge_temperature=judge_temperature,
    )
    result = run_condition(
        event_row=event_row,
        condition=selected_protocol,
        rounds=rounds,
        temperature=temperature,
        model=model,
        seed=seed,
        silence_threshold=silence_threshold,
        quality_source="judge" if selected_protocol == "rank_adaptive_cross_round" else "heuristic",
        judge_model=judge_model,
        judge_temperature=judge_temperature,
        rlaif_candidates=rlaif_candidates,
        rank_adaptive_drop_lowest=rank_adaptive_drop_lowest,
        rank_adaptive_order_temperature=rank_adaptive_order_temperature,
        philosopher_models=philosopher_models,
        identity_masked=identity_masked,
        ablation_no_judge_reranking=ablation_no_judge_reranking,
        ablation_random_silencing=ablation_random_silencing,
    )
    result["router_selected_protocol"] = selected_protocol
    return result


# ── Delegated-subagent protocol ───────────────────────────────────────────────

def run_condition_delegated_subagent(
    event_row,
    rounds: int,
    temperature: float,
    model: str,
    seed: int,
    judge_model: str = JUDGE_MODEL,
    judge_temperature: float = 0.2,
    rlaif_candidates: int = 1,
    philosopher_models: dict | None = None,
    identity_masked: bool = False,
    ablation_no_judge_reranking: bool = False,
) -> dict:
    """Delegated-subagent protocol.

    Phase 1 — Isolation: each agent independently analyses the event with no
    peer context (equivalent to ``no_interaction``).  Produces a private summary.

    Phase 2 — Synthesis debate: a single cross-round debate where the Phase 1
    summaries serve as the shared peer context (rather than previous-round live
    outputs).  Each agent now sees all peers' Phase-1 summaries and must engage.

    This mirrors the delegated-subagent/isolation → synthesis pattern described
    in multi-agent engineering literature: agents first produce independent
    context-bounded subtasks, then debate the aggregated outputs.
    """
    _reset_telemetry()

    rng = random.Random(seed)
    normalized_event = normalize_prompt(event_row["Date"], event_row["Major World Event"])
    philosopher_models = philosopher_models or {p["name"]: model for p in PHILOSOPHERS}

    identity_mask: dict[str, str] = {}
    if identity_masked:
        identity_mask = make_identity_mask(PHILOSOPHERS, rng)

    # ── Phase 1: isolation ────────────────────────────────────────────────────
    phase1_entries: list[dict] = []
    heuristic_quality_scores: list[float] = []

    rng.shuffle(PHILOSOPHERS.copy())  # random order for isolation phase
    isolation_order = PHILOSOPHERS.copy()
    rng.shuffle(isolation_order)

    for idx, philosopher in enumerate(isolation_order):
        real_name = philosopher["name"]
        display_name = identity_mask.get(real_name, real_name)
        iso_philosopher = {**philosopher, "name": display_name}

        prompt = build_prompt(
            philosopher=iso_philosopher,
            normalized_event=normalized_event,
            condition="no_interaction",
            round_num=1,
            peer_context=[],
        )
        speaker_model = philosopher_models.get(real_name, model)
        if rlaif_candidates > 1 and not ablation_no_judge_reranking:
            response, _js = select_response_with_judge(
                prompt=prompt,
                model=speaker_model,
                temperature=temperature,
                event_text=event_row["Major World Event"],
                philosopher_name=display_name,
                judge_model=judge_model,
                judge_temperature=judge_temperature,
                n_candidates=rlaif_candidates,
            )
        else:
            response = ask_llm(prompt, model=speaker_model, temperature=temperature)

        analysis = extract_analysis(response)
        if identity_masked:
            analysis = apply_identity_mask(analysis, identity_mask)
        impact = parse_impact(response)
        quality_score = argument_quality_score(
            response=response,
            analysis=analysis,
            impact=impact,
            peer_names=[],
            require_peer=False,
        )
        heuristic_quality_scores.append(quality_score)
        entry = {
            "round": 0,  # phase marker: round 0 = isolation phase
            "speaker_pos": idx + 1,
            "name": real_name,
            "display_name": display_name,
            "analysis": analysis,
            "impact": impact,
            "engaged": False,
            "quality_score": quality_score,
            "response": response,
            "model": speaker_model,
            "is_silent": False,
            "phase": "isolation",
        }
        phase1_entries.append(entry)

    # ── Phase 2: synthesis debate (one cross-round-style round) ──────────────
    # Phase-1 summaries become the "previous round" peer context
    phase2_entries: list[dict] = []
    rng.shuffle(PHILOSOPHERS.copy())
    synthesis_order = PHILOSOPHERS.copy()
    rng.shuffle(synthesis_order)

    # Build peer context from Phase-1 outputs (with masked names if needed)
    p1_peer_context = [
        {
            "name": e["display_name"],
            "analysis": e["analysis"],
            "impact": e["impact"],
        }
        for e in phase1_entries
    ]

    for idx, philosopher in enumerate(synthesis_order):
        real_name = philosopher["name"]
        display_name = identity_mask.get(real_name, real_name)
        synth_philosopher = {**philosopher, "name": display_name}

        # Provide own Phase-1 summary as self_previous
        self_p1 = next((e for e in phase1_entries if e["name"] == real_name), None)
        self_previous = {"analysis": self_p1["analysis"]} if self_p1 else None

        # Peers are everyone else's Phase-1 summaries
        peer_ctx = [e for e in p1_peer_context if e["name"] != display_name]

        prompt = build_prompt(
            philosopher=synth_philosopher,
            normalized_event=normalized_event,
            condition="cross_round",
            round_num=2,  # round > 1 triggers peer-engagement requirement
            peer_context=peer_ctx,
            self_previous=self_previous,
            peer_feedback_to_self=None,
        )
        speaker_model = philosopher_models.get(real_name, model)
        if rlaif_candidates > 1 and not ablation_no_judge_reranking:
            response, _js = select_response_with_judge(
                prompt=prompt,
                model=speaker_model,
                temperature=temperature,
                event_text=event_row["Major World Event"],
                philosopher_name=display_name,
                judge_model=judge_model,
                judge_temperature=judge_temperature,
                n_candidates=rlaif_candidates,
            )
        else:
            response = ask_llm(prompt, model=speaker_model, temperature=temperature)

        analysis = extract_analysis(response)
        if identity_masked:
            analysis = apply_identity_mask(analysis, identity_mask)
        impact = parse_impact(response)
        peer_names = [e["name"] for e in peer_ctx]
        engaged = has_peer_engagement(response, peer_names)
        quality_score = argument_quality_score(
            response=response,
            analysis=analysis,
            impact=impact,
            peer_names=peer_names,
            require_peer=True,
        )
        heuristic_quality_scores.append(quality_score)
        entry = {
            "round": 1,  # logical round index (1 = synthesis debate)
            "speaker_pos": idx + 1,
            "name": real_name,
            "display_name": display_name,
            "analysis": analysis,
            "impact": impact,
            "engaged": engaged,
            "quality_score": quality_score,
            "response": response,
            "model": speaker_model,
            "is_silent": False,
            "phase": "synthesis",
        }
        phase2_entries.append(entry)

    all_entries = phase1_entries + phase2_entries
    # Only synthesis phase entries contribute to debate-quality metrics
    active_entries = phase2_entries

    # ── Metrics (same formulas as run_condition) ──────────────────────────────
    analyses = [e["analysis"] for e in active_entries if e["analysis"]]
    token_sets_list = [token_set(a) for a in analyses]
    similarities = []
    for i in range(len(token_sets_list)):
        for j in range(i + 1, len(token_sets_list)):
            similarities.append(jaccard(token_sets_list[i], token_sets_list[j]))
    argument_diversity = 1.0 - (statistics.fmean(similarities) if similarities else 0.0)

    impacts_final = [e["impact"] for e in active_entries if e["impact"] is not None]
    impact_std = statistics.pstdev(impacts_final) if len(impacts_final) >= 2 else 0.0
    impact_convergence = max(0.0, 1.0 - min(1.0, impact_std))

    # Phase-1 impacts serve as "round 1" baseline for consensus formation
    impacts_r1 = [e["impact"] for e in phase1_entries if e["impact"] is not None]
    std_r1 = statistics.pstdev(impacts_r1) if len(impacts_r1) >= 2 else 0.0
    if std_r1 > 1e-9:
        consensus_formation = max(0.0, min(1.0, 1.0 - (impact_std ** 2) / (std_r1 ** 2)))
    else:
        consensus_formation = 1.0 if impact_std < 1e-9 else 0.0

    p1_impact = {e["name"]: e["impact"] for e in phase1_entries if e["impact"] is not None}
    p2_impact = {e["name"]: e["impact"] for e in phase2_entries if e["impact"] is not None}
    shared = set(p1_impact) & set(p2_impact)
    persuasion_success = (
        min(1.0, statistics.fmean([abs(p2_impact[n] - p1_impact[n]) for n in shared]) / 2.0)
        if shared else 0.0
    )

    required_engagement = len(active_entries)
    valid_engagement = sum(1 for e in active_entries if e["engaged"])
    engagement_rate_required = valid_engagement / required_engagement if required_engagement else 0.0
    peer_reference_rate = engagement_rate_required

    raw_quality_mean = statistics.fmean(heuristic_quality_scores) if heuristic_quality_scores else 0.0
    quality_norm = max(0.0, min(1.0, (raw_quality_mean + 0.5) / 7.5))

    telemetry = _snapshot_telemetry()

    return {
        "engagement_rate_required": engagement_rate_required,
        "peer_reference_rate": peer_reference_rate,
        "argument_diversity": argument_diversity,
        "impact_convergence": impact_convergence,
        "quality_norm": quality_norm,
        "fuzzy_quality_index": fuzzy_quality_index(
            engagement_rate_required,
            peer_reference_rate,
            argument_diversity,
            impact_std,
            quality_norm,
        ),
        "consensus_formation": consensus_formation,
        "persuasion_success": persuasion_success,
        "raw_entries": all_entries,
        "telemetry": telemetry,
    }


def run_condition(
    event_row,
    condition: str,
    rounds: int,
    temperature: float,
    model: str,
    seed: int,
    silence_threshold: float = 0.0,
    quality_source: str = "heuristic",
    judge_model: str = JUDGE_MODEL,
    judge_temperature: float = 0.2,
    rlaif_candidates: int = 1,
    rank_adaptive_drop_lowest: int = 1,
    rank_adaptive_order_temperature: float = 0.35,
    philosopher_models: dict | None = None,
    identity_masked: bool = False,
    ablation_no_judge_reranking: bool = False,
    ablation_random_silencing: bool = False,
):
    """Run a single debate condition for one event.

    ablation_no_judge_reranking: if True, skip judge reranking even when
        rlaif_candidates > 1 or quality_source == "judge" (use heuristic instead).
    ablation_random_silencing: if True, replace quality-based silencing in
        rank_adaptive_cross_round with uniform-random agent dropout.
    identity_masked: if True, agent names are replaced with anonymised labels
        (Analyst-1/2/3) throughout prompts and outputs.
    """
    # rank_adaptive_cross_round always uses judge scoring to drive its ranking and silence gate
    # unless the no-judge-reranking ablation is active.
    if condition == "rank_adaptive_cross_round" and not ablation_no_judge_reranking:
        quality_source = "judge"

    _reset_telemetry()
    rng = random.Random(seed)
    normalized_event = normalize_prompt(event_row["Date"], event_row["Major World Event"])
    philosopher_models = philosopher_models or {p["name"]: model for p in PHILOSOPHERS}

    identity_mask: dict[str, str] = {}
    if identity_masked:
        identity_mask = make_identity_mask(PHILOSOPHERS, rng)

    all_entries = []
    previous_round_entries = []
    previous_quality: dict = {}  # per-agent judge quality from prior round (used by silence gate)
    cumulative_quality_sum: dict[str, float] = {}
    cumulative_quality_count: dict[str, int] = {}
    silenced_next_round: set[str] = set()
    # For rank_adaptive_cross_round, quality_score stored in entries is the judge score (drives
    # ranking/silence gate).  A parallel heuristic_quality_scores list is maintained so that
    # quality_norm is computed on the same heuristic scale as every other condition.
    heuristic_quality_scores: list = []  # (active turns only)

    for round_num in range(1, rounds + 1):
        if condition == "rank_adaptive_cross_round" and round_num > 1 and previous_round_entries:
            # Promote/demote by previous-round quality with quality-biased randomisation.
            # This avoids a deterministic A->B->C lock-in while preserving adaptivity.
            quality_by_name = {e["name"]: e.get("quality_score", 0.0) for e in previous_round_entries}
            order = weighted_random_order(
                philosophers=PHILOSOPHERS,
                quality_by_name=quality_by_name,
                rng=rng,
                temperature=rank_adaptive_order_temperature,
            )
        else:
            order = PHILOSOPHERS.copy()
            rng.shuffle(order)
        current_round_entries = []

        for idx, philosopher in enumerate(order):
            if condition == "within_round":
                peer_context = current_round_entries
            elif condition in {"cross_round", "rank_adaptive_cross_round"}:
                peer_context = previous_round_entries
            else:
                peer_context = []

            # Silence gate: rank_adaptive agents whose prior-round quality_norm < threshold abstain
            if (
                condition == "rank_adaptive_cross_round"
                and round_num > 1
                and silence_threshold > 0.0
                and not ablation_random_silencing
                and previous_quality.get(philosopher["name"], 1.0) < silence_threshold
            ):
                silent_entry = {
                    "round": round_num,
                    "speaker_pos": idx + 1,
                    "name": philosopher["name"],
                    "analysis": "",
                    "impact": None,
                    "engaged": False,
                    "quality_score": 0.0,
                    "response": "",
                    "is_silent": True,
                }
                current_round_entries.append(silent_entry)
                all_entries.append(silent_entry)
                continue

            # Rank-adaptive optional dropout: silence lowest cumulative-quality agent(s),
            # or random dropout when ablation_random_silencing is active.
            if (
                condition == "rank_adaptive_cross_round"
                and round_num > 1
                and philosopher["name"] in silenced_next_round
            ):
                silent_entry = {
                    "round": round_num,
                    "speaker_pos": idx + 1,
                    "name": philosopher["name"],
                    "analysis": "",
                    "impact": None,
                    "engaged": False,
                    "quality_score": 0.0,
                    "response": "",
                    "is_silent": True,
                }
                current_round_entries.append(silent_entry)
                all_entries.append(silent_entry)
                continue

            # Apply identity mask to philosopher display name
            real_name = philosopher["name"]
            display_name = identity_mask.get(real_name, real_name)
            masked_philosopher = {**philosopher, "name": display_name}

            self_previous = None
            if previous_round_entries:
                self_previous = next(
                    (e for e in previous_round_entries if e["name"] == real_name),
                    None,
                )
                if self_previous and identity_masked:
                    self_previous = {**self_previous, "name": display_name}
            peer_feedback_to_self = []
            if previous_round_entries:
                peer_feedback_to_self = [
                    e.get("analysis", "")
                    for e in previous_round_entries
                    if e["name"] != real_name
                    and real_name.lower() in (e.get("analysis", "").lower())
                ]

            # Build masked peer context
            masked_peer_context = [
                {**e, "name": identity_mask.get(e["name"], e["name"])}
                for e in peer_context
            ] if identity_masked else peer_context

            prompt = build_prompt(
                masked_philosopher,
                normalized_event,
                condition,
                round_num,
                masked_peer_context,
                self_previous=self_previous,
                peer_feedback_to_self=peer_feedback_to_self,
            )
            speaker_model = philosopher_models.get(real_name, model)
            if rlaif_candidates > 1 and not ablation_no_judge_reranking:
                response, selected_judge_score = select_response_with_judge(
                    prompt=prompt,
                    model=speaker_model,
                    temperature=temperature,
                    event_text=event_row["Major World Event"],
                    philosopher_name=display_name,
                    judge_model=judge_model,
                    judge_temperature=judge_temperature,
                    n_candidates=rlaif_candidates,
                )
            else:
                response = ask_llm(prompt, model=speaker_model, temperature=temperature)
                selected_judge_score = None
            analysis = extract_analysis(response)
            if identity_masked:
                analysis = apply_identity_mask(analysis, identity_mask)
            impact = parse_impact(response)

            # peer_names in the masked space (for engagement detection)
            peer_names = [identity_mask.get(p["name"], p["name"]) for p in peer_context] if identity_masked else [p["name"] for p in peer_context]
            engaged = has_peer_engagement(response, peer_names) if peer_names else False
            requires_peer = (condition in {"cross_round", "rank_adaptive_cross_round"} and round_num > 1)
            if quality_source == "judge" and not ablation_no_judge_reranking:
                quality_score = selected_judge_score if selected_judge_score is not None else judge_quality_score(
                    response=response,
                    event_text=event_row["Major World Event"],
                    philosopher_name=display_name,
                    judge_model=judge_model,
                    judge_temperature=judge_temperature,
                )
                # Also compute heuristic score so quality_norm is on the same scale as
                # all other conditions (judge score only drives ranking & silence gate).
                heuristic_score = argument_quality_score(
                    response=response,
                    analysis=analysis,
                    impact=impact,
                    peer_names=peer_names,
                    require_peer=requires_peer,
                )
                heuristic_quality_scores.append(heuristic_score)
            else:
                quality_score = argument_quality_score(
                    response=response,
                    analysis=analysis,
                    impact=impact,
                    peer_names=peer_names,
                    require_peer=requires_peer,
                )

            entry = {
                "round": round_num,
                "speaker_pos": idx + 1,
                "name": real_name,
                "display_name": display_name,
                "analysis": analysis,
                "impact": impact,
                "engaged": engaged,
                "quality_score": quality_score,
                "response": response,
                "model": speaker_model,
            }
            current_round_entries.append(entry)
            all_entries.append(entry)

        previous_round_entries = current_round_entries
        # Track normalised quality per agent for the next-round silence gate and ranking.
        # For rank_adaptive, quality_score in entries is the judge score (already [0,1]).
        # For other conditions it is the heuristic score; normalise with (score + 0.5) / 7.5.
        if quality_source == "judge":
            previous_quality = {
                e["name"]: max(0.0, min(1.0, e["quality_score"]))  # judge score already [0,1]
                for e in current_round_entries
                if not e.get("is_silent", False)
            }
        else:
            previous_quality = {
                e["name"]: max(0.0, min(1.0, (e["quality_score"] + 0.5) / 7.5))
                for e in current_round_entries
                if not e.get("is_silent", False)
            }

        # Update cumulative quality traces for rank-adaptive silencing policy.
        if condition == "rank_adaptive_cross_round":
            for name, q in previous_quality.items():
                cumulative_quality_sum[name] = cumulative_quality_sum.get(name, 0.0) + float(q)
                cumulative_quality_count[name] = cumulative_quality_count.get(name, 0) + 1

            silenced_next_round = set()
            if rank_adaptive_drop_lowest > 0 and round_num < rounds:
                if ablation_random_silencing:
                    # Random dropout ablation: randomly select which agents to silence
                    # (same k as quality-based, but chosen uniformly at random)
                    all_names = list(previous_quality.keys())
                    max_drop = max(0, len(all_names) - 1)
                    k = min(rank_adaptive_drop_lowest, max_drop)
                    if k > 0:
                        rng.shuffle(all_names)
                        silenced_next_round = set(all_names[:k])
                else:
                    candidates = [
                        (
                            cumulative_quality_sum[n] / max(1, cumulative_quality_count[n]),
                            n,
                        )
                        for n in previous_quality.keys()
                    ]
                    # Keep at least one active speaker.
                    max_drop = max(0, len(candidates) - 1)
                    k = min(rank_adaptive_drop_lowest, max_drop)
                    if k > 0:
                        candidates.sort(key=lambda x: (x[0], x[1]))
                        silenced_next_round = {name for _, name in candidates[:k]}

    # Exclude silent turns from all behavioural metrics
    active_entries = [e for e in all_entries if not e.get("is_silent", False)]

    analyses = [e["analysis"] for e in active_entries if e["analysis"]]
    token_sets = [token_set(a) for a in analyses]

    similarities = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            similarities.append(jaccard(token_sets[i], token_sets[j]))
    argument_diversity = 1.0 - (statistics.fmean(similarities) if similarities else 0.0)

    impacts_final_round = [
        e["impact"] for e in active_entries if e["round"] == rounds and e["impact"] is not None
    ]
    impact_std = statistics.pstdev(impacts_final_round) if len(impacts_final_round) >= 2 else 0.0

    # Impact convergence [0,1]: inverted and capped; higher = stronger forecast agreement.
    # Reference cap σ* = 1.0 pp is appropriate for sticky-inflation estimates in this domain.
    impact_convergence = max(0.0, 1.0 - min(1.0, impact_std))

    # Consensus formation [0,1]: variance reduction from round 1 to final round.
    impacts_round1 = [
        e["impact"] for e in active_entries if e["round"] == 1 and e["impact"] is not None
    ]
    std_r1 = statistics.pstdev(impacts_round1) if len(impacts_round1) >= 2 else 0.0
    if std_r1 > 1e-9 and rounds > 1:
        consensus_formation = max(0.0, min(1.0, 1.0 - (impact_std ** 2) / (std_r1 ** 2)))
    else:
        consensus_formation = 1.0 if impact_std < 1e-9 else 0.0

    # Persuasion success [0,1]: normalised mean absolute impact shift per agent across rounds.
    # Scale s* = 2.0 pp: a 2 pp shift in the sticky-inflation estimate is treated as full persuasion.
    if rounds > 1:
        r1_impact = {
            e["name"]: e["impact"]
            for e in active_entries if e["round"] == 1 and e["impact"] is not None
        }
        rf_impact = {
            e["name"]: e["impact"]
            for e in active_entries if e["round"] == rounds and e["impact"] is not None
        }
        shared = set(r1_impact) & set(rf_impact)
        persuasion_success = (
            min(1.0, statistics.fmean([abs(rf_impact[n] - r1_impact[n]) for n in shared]) / 2.0)
            if shared else 0.0
        )
    else:
        persuasion_success = 0.0

    required_engagement = 0
    valid_engagement = 0
    for e in active_entries:
        required = False
        if condition == "within_round" and e["speaker_pos"] > 1:
            required = True
        if condition in {"cross_round", "rank_adaptive_cross_round"} and e["round"] > 1:
            required = True
        if required:
            required_engagement += 1
            if e["engaged"]:
                valid_engagement += 1

    engagement_rate_required = (
        valid_engagement / required_engagement if required_engagement else 0.0
    )

    # comparable metric across all conditions (active turns only)
    peer_reference_rate = (
        sum(1 for e in active_entries if e["engaged"]) / len(active_entries)
        if active_entries else 0.0
    )

    # Normalised quality [0,1], heuristic scale for all conditions.
    # For rank_adaptive_cross_round the judge score drives ranking/silence gate, but
    # quality_norm is computed from the heuristic scores so all conditions are comparable.
    if quality_source == "judge" and heuristic_quality_scores:
        raw_quality_mean = statistics.fmean(heuristic_quality_scores)
    else:
        raw_quality_mean = (
            statistics.fmean([e["quality_score"] for e in active_entries]) if active_entries else 0.0
        )
    quality_norm = max(0.0, min(1.0, (raw_quality_mean + 0.5) / 7.5))

    return {
        "engagement_rate_required": engagement_rate_required,
        "peer_reference_rate": peer_reference_rate,
        "argument_diversity": argument_diversity,
        "impact_convergence": impact_convergence,
        "quality_norm": quality_norm,
        "fuzzy_quality_index": fuzzy_quality_index(
            engagement_rate_required,
            peer_reference_rate,
            argument_diversity,
            impact_std,      # FDQI receives raw std; its internal normalisation is unchanged
            quality_norm,    # FDQI receives quality already normalised to [0,1]
        ),
        "consensus_formation": consensus_formation,
        "persuasion_success": persuasion_success,
        "raw_entries": all_entries,
        "telemetry": _snapshot_telemetry(),
    }


def run_experiment(args):
    data_path = Path(args.data)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_s{args.seed}"
    out_dir = out_root / f"rq1_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with data_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    indexed_rows = list(enumerate(rows))

    if args.event_ids_file:
        ids_path = Path(args.event_ids_file)
        payload = json.loads(ids_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            selected_ids = payload.get("selected_event_ids", [])
        elif isinstance(payload, list):
            selected_ids = payload
        else:
            raise ValueError("--event-ids-file must contain a JSON list or an object with selected_event_ids")
        selected_ids = {int(x) for x in selected_ids}
        indexed_rows = [(i, r) for i, r in indexed_rows if i in selected_ids]
        if not indexed_rows:
            raise ValueError("No dataset rows match --event-ids-file")

    rng = random.Random(args.seed)
    philosopher_models = parse_philosopher_models(args.philosopher_models, args.model)
    validate_model_configuration(
        philosopher_models=philosopher_models,
        judge_model=args.judge_model,
        allow_judge_speaker_overlap=args.allow_judge_speaker_overlap,
    )
    selected = []

    if args.event_order == "sequential":
        start = max(0, args.start_index)
        end = len(indexed_rows) if args.events <= 0 else min(len(indexed_rows), start + args.events)
        selected = indexed_rows[start:end]
    else:
        grouped = defaultdict(list)
        for idx, r in indexed_rows:
            grouped[classify_relation(r.get("Inflation Relation Confirmed?", ""))].append((idx, r))

        target_events = len(rows) if args.events <= 0 else args.events
        per_bucket = max(1, target_events // 3)
        for bucket in ["yes", "no", "indirect_or_other"]:
            pool = grouped.get(bucket, [])
            rng.shuffle(pool)
            selected.extend(pool[:per_bucket])

        if len(selected) < target_events:
            selected_ids = {idx for idx, _ in selected}
            remaining = [(idx, r) for idx, r in indexed_rows if idx not in selected_ids]
            rng.shuffle(remaining)
            selected.extend(remaining[: target_events - len(selected)])

        selected = selected[:target_events]

    conditions = DEFAULT_CONDITIONS.copy()
    if args.include_no_interaction:
        conditions.append("no_interaction")
    if args.include_router:
        conditions.append("router_cross_round")
    if args.include_delegated_subagent:
        conditions.append("delegated_subagent")

    # Ablation flags
    ablation_no_judge_reranking = getattr(args, "ablation_no_judge_reranking", False)
    ablation_random_silencing = getattr(args, "ablation_random_silencing", False)
    identity_masked = getattr(args, "identity_masked", False)
    ablation_judge_model = getattr(args, "ablation_judge_model", "") or args.judge_model

    metric_rows = []
    trace_rows = []

    n_events = len(selected)
    _t0 = time.monotonic()
    print(f"[seed={args.seed}] Starting {n_events} events × {len(conditions)} conditions × {args.repeats} repeat(s) × {args.rounds} rounds  (candidates={args.rlaif_candidates})", flush=True)

    for local_event_idx, (source_index, row) in enumerate(selected):
        for rep in range(args.repeats):
            base_seed = args.seed + source_index * 1000 + rep * 10
            for condition in conditions:
                cond_seed = base_seed  # parity: same seed schedule per condition

                if condition == "router_cross_round":
                    result = run_condition_router(
                        event_row=row,
                        rounds=args.rounds,
                        temperature=args.temperature,
                        model=args.model,
                        seed=cond_seed,
                        silence_threshold=args.silence_threshold,
                        judge_model=ablation_judge_model,
                        judge_temperature=args.judge_temperature,
                        rlaif_candidates=args.rlaif_candidates,
                        rank_adaptive_drop_lowest=args.rank_adaptive_drop_lowest,
                        rank_adaptive_order_temperature=args.rank_adaptive_order_temperature,
                        philosopher_models=philosopher_models,
                        identity_masked=identity_masked,
                        ablation_no_judge_reranking=ablation_no_judge_reranking,
                        ablation_random_silencing=ablation_random_silencing,
                    )
                elif condition == "delegated_subagent":
                    result = run_condition_delegated_subagent(
                        event_row=row,
                        rounds=args.rounds,
                        temperature=args.temperature,
                        model=args.model,
                        seed=cond_seed,
                        judge_model=ablation_judge_model,
                        judge_temperature=args.judge_temperature,
                        rlaif_candidates=args.rlaif_candidates,
                        philosopher_models=philosopher_models,
                        identity_masked=identity_masked,
                        ablation_no_judge_reranking=ablation_no_judge_reranking,
                    )
                else:
                    result = run_condition(
                        event_row=row,
                        condition=condition,
                        rounds=args.rounds,
                        temperature=args.temperature,
                        model=args.model,
                        seed=cond_seed,
                        silence_threshold=args.silence_threshold,
                        quality_source=args.quality_source,
                        judge_model=ablation_judge_model,
                        judge_temperature=args.judge_temperature,
                        rlaif_candidates=args.rlaif_candidates,
                        rank_adaptive_drop_lowest=args.rank_adaptive_drop_lowest,
                        rank_adaptive_order_temperature=args.rank_adaptive_order_temperature,
                        philosopher_models=philosopher_models,
                        identity_masked=identity_masked,
                        ablation_no_judge_reranking=ablation_no_judge_reranking,
                        ablation_random_silencing=ablation_random_silencing,
                    )

                telem = result.get("telemetry", {})
                metric_rows.append(
                    {
                        "event_id": source_index,
                        "local_event_id": local_event_idx,
                        "repeat": rep,
                        "date": row["Date"],
                        "relation_bucket": classify_relation(row.get("Inflation Relation Confirmed?", "")),
                        "condition": condition,
                        "router_selected_protocol": result.get("router_selected_protocol", ""),
                        "quality_source": args.quality_source,  # quality_norm always uses heuristic scale
                        "rlaif_candidates": args.rlaif_candidates,
                        "ablation_no_judge_reranking": ablation_no_judge_reranking,
                        "ablation_random_silencing": ablation_random_silencing,
                        "identity_masked": identity_masked,
                        "philosopher_models": json.dumps(philosopher_models, sort_keys=True),
                        "engagement_rate_required": result["engagement_rate_required"],
                        "peer_reference_rate": result["peer_reference_rate"],
                        "argument_diversity": result["argument_diversity"],
                        "impact_convergence": result["impact_convergence"],
                        "quality_norm": result["quality_norm"],
                        "fuzzy_quality_index": result["fuzzy_quality_index"],
                        "consensus_formation": result["consensus_formation"],
                        "persuasion_success": result["persuasion_success"],
                        # ── Telemetry ──────────────────────────────────────────
                        "gen_calls": telem.get("gen_calls", 0),
                        "gen_tokens_total": telem.get("gen_tokens_total", 0),
                        "gen_latency_ms_total": round(telem.get("gen_latency_ms_total", 0.0), 1),
                        "judge_calls": telem.get("judge_calls", 0),
                        "judge_tokens_total": telem.get("judge_tokens_total", 0),
                        "judge_latency_ms_total": round(telem.get("judge_latency_ms_total", 0.0), 1),
                        "total_calls": telem.get("total_calls", 0),
                        "total_tokens": telem.get("total_tokens", 0),
                        "total_latency_ms": round(telem.get("total_latency_ms", 0.0), 1),
                    }
                )

                for e in result["raw_entries"]:
                    trace_rows.append(
                        {
                            "event_id": source_index,
                            "local_event_id": local_event_idx,
                            "repeat": rep,
                            "condition": condition,
                            "round": e["round"],
                            "speaker_pos": e["speaker_pos"],
                            "name": e["name"],
                            "display_name": e.get("display_name", e["name"]),
                            "phase": e.get("phase", ""),
                            "engaged": e["engaged"],
                            "quality_score": e["quality_score"],
                            "model": e.get("model", args.model),
                            "impact": "" if e["impact"] is None else e["impact"],
                            "analysis": e["analysis"],
                            "is_silent": e.get("is_silent", False),
                        }
                    )

        # ── per-event progress ────────────────────────────────────────────────
        done = local_event_idx + 1
        elapsed = time.monotonic() - _t0
        rate = elapsed / done  # seconds per event
        remaining = rate * (n_events - done)
        eta_h, eta_r = divmod(int(remaining), 3600)
        eta_m, eta_s = divmod(eta_r, 60)
        el_h, el_r = divmod(int(elapsed), 3600)
        el_m, el_s = divmod(el_r, 60)
        pct = 100.0 * done / n_events
        print(
            f"[seed={args.seed}] event {done:>3}/{n_events}  "
            f"{pct:5.1f}%  elapsed {el_h}h{el_m:02d}m{el_s:02d}s  "
            f"rate {rate:.1f}s/event  ETA {eta_h}h{eta_m:02d}m{eta_s:02d}s",
            flush=True,
        )

    metrics_csv = out_dir / "metrics_by_run.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        w.writeheader()
        w.writerows(metric_rows)

    trace_csv = out_dir / "trace_entries.csv"
    with trace_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
        w.writeheader()
        w.writerows(trace_rows)

    # Summary stats + significance tests
    by_condition = defaultdict(list)
    for r in metric_rows:
        by_condition[r["condition"]].append(r)

    metric_names = [
        "engagement_rate_required",
        "peer_reference_rate",
        "argument_diversity",
        "impact_convergence",
        "quality_norm",
        "fuzzy_quality_index",
        "consensus_formation",
        "persuasion_success",
    ]
    telemetry_cols = [
        "gen_calls", "gen_tokens_total", "gen_latency_ms_total",
        "judge_calls", "judge_tokens_total", "judge_latency_ms_total",
        "total_calls", "total_tokens", "total_latency_ms",
    ]

    summary = {"config": vars(args), "conditions": {}, "paired_tests": {}, "telemetry_summary": {}}

    for cond, rows_cond in by_condition.items():
        summary["conditions"][cond] = {}
        for m in metric_names:
            vals = [float(x[m]) for x in rows_cond]
            lo, hi = bootstrap_ci(vals, seed=args.seed)
            summary["conditions"][cond][m] = {
                "n": len(vals),
                "mean": statistics.fmean(vals),
                "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
                "ci95_low": lo,
                "ci95_high": hi,
            }
        # Telemetry summary per condition
        summary["telemetry_summary"][cond] = {}
        for tc in telemetry_cols:
            tc_vals = [float(x.get(tc, 0)) for x in rows_cond]
            summary["telemetry_summary"][cond][tc] = {
                "mean": statistics.fmean(tc_vals) if tc_vals else 0.0,
                "total": sum(tc_vals),
            }

    # paired tests using key=(event_id, repeat)
    idx = defaultdict(dict)
    for r in metric_rows:
        idx[(r["event_id"], r["repeat"])][r["condition"]] = r

    pairs = [
        ("within_round", "cross_round"),
        ("within_round", "rank_adaptive_cross_round"),
        ("rank_adaptive_cross_round", "cross_round"),
    ]
    if "no_interaction" in conditions:
        pairs.append(("within_round", "no_interaction"))
    if "router_cross_round" in conditions:
        pairs.extend([
            ("within_round", "router_cross_round"),
            ("rank_adaptive_cross_round", "router_cross_round"),
        ])
    if "delegated_subagent" in conditions:
        pairs.extend([
            ("within_round", "delegated_subagent"),
            ("rank_adaptive_cross_round", "delegated_subagent"),
        ])
    for a, b in pairs:
        key = f"{a}_vs_{b}"
        summary["paired_tests"][key] = {}
        for m in metric_names:
            x = []
            y = []
            for k, cond_map in idx.items():
                if a in cond_map and b in cond_map:
                    x.append(float(cond_map[a][m]))
                    y.append(float(cond_map[b][m]))
            p = permutation_paired_test(x, y, seed=args.seed)
            d = cohens_d_paired(x, y)
            summary["paired_tests"][key][m] = {
                "n_pairs": len(x),
                "mean_diff": (statistics.fmean([i - j for i, j in zip(x, y)]) if x else None),
                "p_value_perm_two_sided": p,
                "cohens_d_paired": d,
            }

    summary_json = out_dir / "summary_stats.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Optional visualization
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.ravel()
        preferred_conds = ["within_round", "cross_round", "rank_adaptive_cross_round", "no_interaction"]
        conds = [c for c in preferred_conds if c in summary["conditions"]]
        for ax, m in zip(axes, metric_names):
            means = [summary["conditions"][c][m]["mean"] for c in conds]
            lows = [summary["conditions"][c][m]["ci95_low"] for c in conds]
            highs = [summary["conditions"][c][m]["ci95_high"] for c in conds]
            err_low = [means[i] - lows[i] for i in range(len(conds))]
            err_high = [highs[i] - means[i] for i in range(len(conds))]
            ax.bar(conds, means)
            ax.errorbar(conds, means, yerr=[err_low, err_high], fmt="none", capsize=4)
            ax.set_title(m)
            ax.tick_params(axis="x", rotation=20)

        fig.tight_layout()
        fig.savefig(out_dir / "metrics_overview.png", dpi=180)
        plt.close(fig)
    except Exception as exc:
        (out_dir / "plot_error.txt").write_text(
            f"Plot generation skipped: {exc}\nInstall matplotlib to enable charts.",
            encoding="utf-8",
        )

    print(f"Saved outputs to: {out_dir}")
    print(f"- {metrics_csv.name}")
    print(f"- {trace_csv.name}")
    print(f"- {summary_json.name}")
    if (out_dir / "metrics_overview.png").exists():
        print("- metrics_overview.png")


def main():
    parser = argparse.ArgumentParser(description="Quick RQ1 experiment: within-round vs cross-round vs rank-adaptive cross-round")
    parser.add_argument("--data", default="data.csv", help="Path to CSV dataset")
    parser.add_argument("--output-dir", default="outputs", help="Directory for experiment artifacts")
    parser.add_argument("--events", type=int, default=18, help="Number of events to sample; use <=0 with sequential order to process all remaining rows")
    parser.add_argument("--start-index", type=int, default=0, help="Start index for sequential full-dataset chunking")
    parser.add_argument("--event-order", choices=["stratified", "sequential"], default="stratified", help="Sampling/order mode")
    parser.add_argument("--repeats", type=int, default=2, help="Repeats per event")
    parser.add_argument("--rounds", type=int, default=2, help="Debate rounds")
    parser.add_argument("--temperature", type=float, default=0.4, help="Generation temperature")
    parser.add_argument("--model", default=GENERATION_MODEL, help="Generation model")
    parser.add_argument(
        "--event-ids-file", default="",
        help="Optional JSON file with selected event IDs for preprocessing filter (either [ids] or {selected_event_ids:[...]})",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--silence-threshold", type=float, default=0.0,
        help="Quality threshold [0,1] for rank_adaptive_cross_round silence gate "
             "(0=disabled; agents with prior-round quality_norm below threshold abstain next round)",
    )
    parser.add_argument(
        "--rank-adaptive-drop-lowest", type=int, default=1,
        help="In rank_adaptive_cross_round, number of lowest cumulative-quality agents to silence each next round (0=disabled)",
    )
    parser.add_argument(
        "--rank-adaptive-order-temperature", type=float, default=0.35,
        help="Sampling temperature for quality-biased random order in rank_adaptive_cross_round (lower=more deterministic)",
    )
    parser.add_argument(
        "--include-no-interaction", action="store_true",
        help="Include no_interaction as an optional diagnostic baseline (excluded by default)",
    )
    parser.add_argument(
        "--quality-source", choices=["heuristic", "judge"], default="heuristic",
        help="Quality signal used for adaptive ordering and quality metrics",
    )
    parser.add_argument(
        "--judge-model", default=JUDGE_MODEL,
        help="Judge model name used when --quality-source judge",
    )
    parser.add_argument(
        "--allow-judge-speaker-overlap", action="store_true",
        help="Allow the judge model to also be used as a speaking model (not recommended; introduces same-model bias)",
    )
    parser.add_argument(
        "--judge-temperature", type=float, default=0.2,
        help="Judge sampling temperature when --quality-source judge",
    )
    parser.add_argument(
        "--rlaif-candidates", type=int, default=1,
        help="Minimal RLAIF mode: generate this many candidates per turn and select the highest judge-scored response (1=disabled)",
    )
    parser.add_argument(
        "--philosopher-models", default="",
        help="Optional per-agent model mapping, e.g. Agent A=llama3.2,Agent B=qwen2.5:3b,Agent C=gpt-oss:20b",
    )

    # ── New protocol flags ────────────────────────────────────────────────────
    parser.add_argument(
        "--include-router", action="store_true",
        help="Include router_cross_round protocol: judge classifies event complexity and "
             "routes to within_round/cross_round/rank_adaptive_cross_round accordingly.",
    )
    parser.add_argument(
        "--include-delegated-subagent", action="store_true",
        help="Include delegated_subagent protocol: agents produce independent summaries "
             "(Phase 1), then engage in a single cross-round synthesis debate (Phase 2).",
    )

    # ── Ablation flags ────────────────────────────────────────────────────────
    parser.add_argument(
        "--ablation-no-judge-reranking", action="store_true",
        help="Ablation: disable judge-based RLAIF reranking and quality-driven ordering; "
             "use heuristic quality for all conditions including rank_adaptive_cross_round.",
    )
    parser.add_argument(
        "--ablation-judge-model", default="",
        help="Ablation: substitute an alternate judge model (e.g. llama3.2) to test "
             "judge-model sensitivity. Overrides --judge-model for this run only.",
    )
    parser.add_argument(
        "--ablation-random-silencing", action="store_true",
        help="Ablation: replace quality-based agent silencing in rank_adaptive_cross_round "
             "with uniform-random dropout (same k), to test whether adaptivity adds value.",
    )
    parser.add_argument(
        "--identity-masked", action="store_true",
        help="Ablation: replace agent names (Agent A/B/C) with anonymous labels "
             "(Analyst-1/2/3) to measure identity-label bias on engagement and quality.",
    )

    args = parser.parse_args()

    run_experiment(args)


if __name__ == "__main__":
    main()
