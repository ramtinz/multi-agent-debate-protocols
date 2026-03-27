import random
import re

import requests
import streamlit as st


OLLAMA_URL = "http://localhost:11434/api/generate"

DEFAULT_GENERATION_MODEL = "llama3.2"
DEFAULT_JUDGE_MODEL = "mistral"

AGENTS = [
    {
        "name": "Agent A",
        "lens": "Pragmatic Outcomes",
        "directive": "Evaluate practical consequences and medium-term macro spillovers.",
    },
    {
        "name": "Agent B",
        "lens": "Strategic Dynamics",
        "directive": "Analyze power shifts, disruption risks, and strategic adaptation.",
    },
    {
        "name": "Agent C",
        "lens": "Institutional Stability",
        "directive": "Assess social coordination, institutional stability, and policy credibility.",
    },
]

PROTOCOL_LABELS = {
    "within_round": "WR",
    "cross_round": "CR",
    "rank_adaptive_cross_round": "RA-CR",
    "no_interaction": "NI",
}

EXAMPLE_EVENTS = [
    "The US announces a new 10% tariff on a broad category of imported consumer electronics.",
    "OPEC+ announces an unexpected production cut while global oil inventories are already tight.",
    "A major US bank reports tighter lending standards after a quarter of deposit outflows.",
]


def ask_llm(prompt: str, model: str, temperature: float = 0.4) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 180,
        },
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json().get("response", "").strip()


def extract_analysis(text: str) -> str:
    for line in text.splitlines():
        if line.strip().lower().startswith("analysis:"):
            return line.split(":", 1)[1].strip()
    return text.strip()


def extract_impact(text: str) -> str:
    for line in text.splitlines():
        if line.strip().lower().startswith("impact:"):
            return line.split(":", 1)[1].strip()
    match = re.search(r"[-+]?\d*\.?\d+\s*%", text)
    return match.group(0) if match else "N/A"


def build_prompt(agent: dict, event: str, protocol: str, round_num: int, peer_context: list[dict], self_previous: str | None = None) -> str:
    base = (
        f"You are {agent['name']}.\n"
        f"Analytical lens: {agent['lens']}.\n"
        f"Directive: {agent['directive']}\n\n"
        f"Event: {event}\n"
        f"Debate protocol: {PROTOCOL_LABELS[protocol]}\n"
        f"Round: {round_num}\n\n"
        "Output exactly two lines:\n"
        "Analysis: <brief reasoning>\n"
        "Impact: <expected 12-month inflation change, e.g., +0.4%>\n"
    )

    if protocol == "no_interaction":
        return base + "\nDo not reference other agents."

    if protocol == "within_round":
        if not peer_context:
            return base + "\nThis is an opening turn. Do not reference peers yet."
        peer_text = "\n".join(f"- {p['name']}: {p['analysis']}" for p in peer_context)
        return (
            base
            + "\nEarlier same-round peer statements:\n"
            + peer_text
            + "\nIn your analysis, explicitly mention at least one peer by name and state whether you agree, disagree, challenge, or support."
        )

    if protocol in {"cross_round", "rank_adaptive_cross_round"}:
        if round_num == 1 or not peer_context:
            return base + "\nThis is an opening turn. Do not reference peers yet."
        peer_text = "\n".join(f"- {p['name']}: {p['analysis']}" for p in peer_context)
        memory = f"\nYour previous-round view: {self_previous}\n" if self_previous else "\n"
        return (
            base
            + "\nPrevious-round peer statements:\n"
            + peer_text
            + memory
            + "In your analysis, explicitly mention at least one peer by name and state whether you agree, disagree, challenge, or support."
        )

    return base


def judge_agent_responses(event: str, responses: list[dict], judge_model: str) -> dict[str, float]:
    prompt_lines = [
        "Score each agent response from 0 to 10 for relevance, clarity, and plausibility.",
        "Return one line per agent in this exact format: Agent A: 7.5",
        f"Event: {event}",
        "",
    ]
    for item in responses:
        prompt_lines.append(f"{item['name']}: {item['analysis']} | Impact: {item['impact']}")
    raw = ask_llm("\n".join(prompt_lines), model=judge_model, temperature=0.2)

    scores = {}
    for line in raw.splitlines():
        match = re.match(r"^(Agent [ABC]):\s*([0-9]+(?:\.[0-9]+)?)", line.strip())
        if match:
            scores[match.group(1)] = float(match.group(2))

    for item in responses:
        scores.setdefault(item["name"], 5.0)
    return scores


def run_protocol(event: str, protocol: str, generation_model: str, judge_model: str) -> tuple[list[dict], dict | None]:
    rounds = []
    prior_round = []
    self_memory = {}
    adaptive_meta = None

    for round_num in (1, 2):
        if protocol == "within_round":
            order = AGENTS[:]
            random.shuffle(order)
            round_outputs = []
            for agent in order:
                response = ask_llm(
                    build_prompt(agent, event, protocol, round_num, round_outputs),
                    model=generation_model,
                    temperature=0.4,
                )
                round_outputs.append(
                    {
                        "name": agent["name"],
                        "analysis": extract_analysis(response),
                        "impact": extract_impact(response),
                    }
                )
        elif protocol == "no_interaction":
            order = AGENTS[:]
            random.shuffle(order)
            round_outputs = []
            for agent in order:
                response = ask_llm(
                    build_prompt(agent, event, protocol, round_num, []),
                    model=generation_model,
                    temperature=0.4,
                )
                round_outputs.append(
                    {
                        "name": agent["name"],
                        "analysis": extract_analysis(response),
                        "impact": extract_impact(response),
                    }
                )
        else:
            if protocol == "rank_adaptive_cross_round" and round_num == 2 and prior_round:
                scores = judge_agent_responses(event, prior_round, judge_model)
                ranked = sorted(AGENTS, key=lambda a: scores.get(a["name"], 0.0), reverse=True)
                active = ranked[:2]
                silenced = ranked[2]["name"]
                order = active[:]
                adaptive_meta = {
                    "scores": scores,
                    "silenced": silenced,
                }
            else:
                order = AGENTS[:]
                random.shuffle(order)

            round_outputs = []
            for agent in order:
                previous_self = self_memory.get(agent["name"])
                response = ask_llm(
                    build_prompt(agent, event, protocol, round_num, prior_round, previous_self),
                    model=generation_model,
                    temperature=0.4,
                )
                round_outputs.append(
                    {
                        "name": agent["name"],
                        "analysis": extract_analysis(response),
                        "impact": extract_impact(response),
                    }
                )

        rounds.append(
            {
                "round": round_num,
                "order": [item["name"] for item in order],
                "entries": round_outputs,
            }
        )

        prior_round = round_outputs
        self_memory = {item["name"]: item["analysis"] for item in round_outputs}

    return rounds, adaptive_meta


def render_round(round_data: dict) -> None:
    st.markdown(f"**Round {round_data['round']}**")
    st.caption(f"Order: {', '.join(round_data['order'])}")
    for entry in round_data["entries"]:
        with st.expander(entry["name"], expanded=True):
            st.write(entry["analysis"])
            st.write(f"**Impact:** {entry['impact']}")


def main() -> None:
    st.set_page_config(page_title="Multi-Agent Debate Demo", layout="wide")
    st.title("Multi-Agent Debate Demo")
    st.write(
        "This app is an intuitive demonstration of debate protocols for LLM agents. "
        "It is not a full-fidelity reproduction of the experimental workflow in the preprint."
    )

    with st.sidebar:
        st.subheader("Configuration")
        protocol = st.selectbox(
            "Protocol",
            options=[
                "within_round",
                "cross_round",
                "rank_adaptive_cross_round",
                "no_interaction",
            ],
            format_func=lambda x: f"{PROTOCOL_LABELS[x]} — {x.replace('_', ' ')}",
        )
        generation_model = st.text_input("Generation model", value=DEFAULT_GENERATION_MODEL)
        judge_model = st.text_input("Judge model", value=DEFAULT_JUDGE_MODEL)
        st.caption("RA-CR uses the judge to rank round-1 agent outputs and silence the lowest-ranked agent in round 2.")

        st.subheader("Example events")
        for example in EXAMPLE_EVENTS:
            st.code(example, language=None)

    event = st.text_area(
        "Event",
        value=EXAMPLE_EVENTS[0],
        height=100,
        help="Use a short but concrete economic or geopolitical event description.",
    )

    col1, col2 = st.columns([1, 2])
    with col1:
        run_clicked = st.button("Run debate", use_container_width=True)
    with col2:
        st.info("The demo runs exactly two rounds to stay aligned with the main paper setup.")

    if not run_clicked:
        return

    if not event.strip():
        st.error("Please enter an event description.")
        return

    try:
        with st.spinner("Running debate..."):
            rounds, adaptive_meta = run_protocol(event.strip(), protocol, generation_model.strip(), judge_model.strip())
    except Exception as exc:
        st.error(f"Run failed: {exc}")
        st.caption("Make sure Ollama is running locally and the selected models are available.")
        return

    st.subheader("Transcript")
    for round_data in rounds:
        render_round(round_data)

    if adaptive_meta:
        st.subheader("RA-CR adaptation")
        st.write(f"Silenced in round 2: **{adaptive_meta['silenced']}**")
        score_cols = st.columns(3)
        for idx, agent in enumerate(["Agent A", "Agent B", "Agent C"]):
            score_cols[idx].metric(agent, f"{adaptive_meta['scores'].get(agent, 0.0):.1f}")

    st.subheader("Final-round outputs")
    final_entries = rounds[-1]["entries"]
    for entry in sorted(final_entries, key=lambda item: item["name"]):
        st.write(f"**{entry['name']}**: {entry['analysis']}  \nImpact: {entry['impact']}")

    st.caption(
        "This demo is for intuition and communication. The preprint results come from controlled runs, "
        "matched settings, and aggregated analysis rather than from a single interactive session."
    )


if __name__ == "__main__":
    main()
