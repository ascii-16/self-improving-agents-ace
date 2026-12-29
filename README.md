# Self-Improving Agent with ACE

A local research-assistant prototype that uses Ollama for tool-using tasks and
an Agentic Context Engineering (ACE) workflow to learn reusable lessons from
evaluated runs. Curated lessons are benchmarked before they can become part of
the persistent system prompt.

## What the repository does

- Answers questions using a local Ollama model and two tools:
  - `calculate` for arithmetic.
  - `search_knowledge` for the local knowledge base and ACE playbook.
- Evaluates agent runs against benchmark tasks for answer content, numeric
  results, and tool-policy compliance.
- Uses the ACE Generator, Reflector, and Curator to propose, review, and store
  lessons in `data/ace_playbook.json`.
- Compares the active system prompt with a candidate containing curated
  lessons. Lessons are not injected dynamically per task; a candidate is
  promoted into `prompts/system.md` only when it passes the benchmark gate.

This is an experimental, benchmark-driven ACE prototype, not a full
reproduction of the research system.

## How the ACE cycle works here

1. Run the benchmark suite. Responses and tool calls are recorded in
   `traces/executions.jsonl`; aggregate and per-task results are written under
   `artifacts/`.
2. The **Generator** analyzes evaluated experiences and proposes reusable
   lessons with evidence references.
3. The **Reflector** checks each proposal against the original executions for
   evidence quality, generalizability, redundancy, and actionability.
4. The **Curator** persists approved lessons to `data/ace_playbook.json`.
5. Prompt promotion tests the current and proposed system prompts on the same
   benchmark. It updates `prompts/system.md` only if the proposed prompt:
   - improves average score by at least 0.001;
   - does not reduce success rate or tool accuracy;
   - has no task-level score regressions; and
   - has no execution errors during either run.

The evaluation runner scores tool-policy compliance at 40% and answer content
at 60%. Content scoring checks required terms and expected numbers, so benchmark
scores should be treated as task-specific signals, not a general measure of
language-model quality.

## Requirements

- Python 3.10 or later.
- [Ollama](https://ollama.com/) running locally at `http://localhost:11434`.
- The execution and optimizer models:
  - `qwen3.5:4b`
  - `qwen3.5:9b-q4_K_M`

Install Python dependencies and pull the models:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b-q4_K_M
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

## Run the agent

```bash
PYTHONPATH=. python -m app.main
```

Type `exit` or `quit` to end the interactive session.

## Run evaluations and ACE

Run all tasks in `data/benchmarks.json`:

```bash
PYTHONPATH=. python -m app.evaluation.runner
```

Then run the full ACE cycle using the generated report and traces:

```bash
PYTHONPATH=. python -m app.ace.cycle \
  --results artifacts/baseline_results.json \
  --max-experiences 10
```

The cycle runs prompt promotion after curation by default. This performs two
full benchmark runs and can take time. To run Generator, Reflector, and Curator
without prompt promotion:

```bash
PYTHONPATH=. python -m app.ace.cycle \
  --results artifacts/baseline_results.json \
  --skip-prompt-promotion
```

To run prompt promotion separately against the existing playbook:

```bash
PYTHONPATH=. python -m app.ace.prompt_promotion
```

Comparison reports and candidate prompts are written under `artifacts/ace/`.
The active prompt is `prompts/system.md`; failed candidates leave it unchanged.

## Repository layout

```text
app/
  ace/             Generator, Reflector, Curator, cycle, prompt promotion
  evaluation/      Benchmark runner, scoring, repeatability
  agent.py         Tool-using research assistant
  tools.py         Local calculator, knowledge search, tool-policy filtering
data/
  benchmarks.json  Benchmark tasks and tool policies
  knowledge.json   Local reference material
  ace_playbook.json Curated ACE lessons
prompts/
  system.md        Persistent system prompt and promoted lessons
traces/            Execution JSONL (generated, git-ignored)
artifacts/         Reports and candidate prompts (generated, git-ignored)
tests/             Unit tests
```

Run the test suite with:

```bash
PYTHONPATH=. python -m pytest -q
```

## Research paper

- Qizheng Zhang et al., [Agentic Context Engineering: Evolving Contexts for
  Self-Improving Language Models](https://arxiv.org/abs/2510.04618), ICLR 2026.
  This paper describes ACE's evolving-playbook approach and its
  Generator-Reflector-Curator structure.

This repository is an independent prototype inspired by ACE; it does not
reproduce the paper's experiments or published results.
