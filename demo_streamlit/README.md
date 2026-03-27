# Streamlit Demo

This demo is a lightweight public-facing illustration of multi-agent debate.

It is intended to help readers and viewers understand the intuition behind the debate protocols in the preprint, but it is **not** a full-fidelity implementation of the exact experimental pipeline used in the paper.

## What this demo shows

- three role-conditioned LLM agents
- four debate protocols:
  - `WR` (Within-round)
  - `CR` (Cross-round)
  - `RA-CR` (Rank-adaptive cross-round)
  - `NI` (No interaction)
- two debate rounds
- optional judge-based ranking and silencing in `RA-CR`

## What this demo does not reproduce exactly

- paired experimental runs across many events and seeds
- best-of-2 draft selection per model turn
- the exact analysis and reporting pipeline from the preprint
- batch aggregation, statistical testing, and figure generation

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects a local Ollama server at `http://localhost:11434` and works best if these models are available:

```bash
ollama pull llama3.2
ollama pull mistral
```
