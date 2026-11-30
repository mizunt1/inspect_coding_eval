# Stage 2: agents writing ML code with Inspect

## Outline of what this code does

This repo uses [Inspect](https://inspect.aisi.org.uk/) to get coding agents to write code.
The agent is Claude Code (via the `inspect-swe` package), driven by whichever model you pass with `--model`
(e.g. a Hugging Face-served model). Inspect routes all of Claude Code's model calls to that model.

The agent is provided with the following tools:
- Claude Code's built-in tools: Bash (run shell commands), Read / Write / Edit (files), Glob / Grep (search files), etc.
- `web_search`: web search through Tavily (Inspect's `web_search("tavily")`, passed in with `bridged_tools`).
- Claude Code's own `WebSearch` and `WebFetch` are disabled (its WebSearch only works with Anthropic models).

The agent writes code inside a Docker container. The container is built from the `Dockerfile` in this folder and is
pre-loaded with numpy, pandas, scikit-learn, torch and torchvision. **The container has no internet access**
(Inspect disables networking), so the agent cannot `pip install` anything: add any extra packages to the `Dockerfile`.

The tasks for which the agent writes code are in `dataset.json`. Each task has:
- `id`: name of the task (used in output file names)
- `input`: the instruction given to the agent
- `target`: what success looks like (used by the grader model)
- `files`: which files are put in the Docker container for the agent, as `"<path in container>": "<path in this repo>"`.
  Currently it is the `data_loading.py` script, which provides the functions the agent uses to load data,
  and the Adult dataset (`adult.data`, `adult.test`, `adult.json`). Files go under `/root`, where the agent works,
  so `data_loading.py`'s default paths are `/root/FFB/datasets/<dataset>/raw`.

The agent is also given the instructions in `system_prompt.txt` (which architecture to use, how to load data, what CSV to output).
The agent is asked to output a CSV of predictions for the test inputs of the dataset.

At the end, what is saved (under `outputs/`) is:
- `<id>_<date>_<time>.tgz`: everything the agent created in `/root` (code, CSV of predictions, ...), excluding the input files
- `<id>_<date>_<time>_trace.json`: the trace of the agent (every message, tool call and tool result)

The Docker container is then deleted after completion of the task. The full log of each run (also including raw
model calls and timings) is in `logs/`.

## Setup (once)

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, from this folder, install the Python dependencies:

```bash
cd stage_2
uv sync
```

### 2. Install and set up Docker

Docker runs the containers the agent works in. You need admin (`sudo`) rights on the machine for this.
Docker is usually **not** available on shared clusters (e.g. Mila compute nodes); use a machine where you control Docker,
such as a laptop or VM. That machine does not need a GPU when using Hugging Face-served models.

**Linux (Ubuntu/Debian):**

```bash
# Install Docker Engine using Docker's official install script
curl -fsSL https://get.docker.com | sudo sh

# Start Docker now and on every boot
sudo systemctl enable --now docker

# Allow your user to use Docker without sudo
sudo usermod -aG docker $USER
```

Then **log out and log back in** (for SSH: `exit` and reconnect), so the new group takes effect.
Opening a new terminal is not enough. (Alternatively, run `newgrp docker`, which only affects that one terminal.)

**macOS / Windows:** install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and start it.

**Check that Docker works:**

```bash
groups            # Linux: should include "docker"
docker version    # should show a "Server" section with no errors
```

Common errors:
- `permission denied while trying to connect to the docker API`: you are not in the `docker` group yet,
  or you have not logged out and back in since adding yourself.
- `Cannot connect to the Docker daemon ... Is the docker daemon running?`: start it with `sudo systemctl start docker`
  (or start Docker Desktop).

**Build the agent's image (optional, but shows errors early).** Inspect builds it automatically on the first run,
but building it yourself first lets you see the progress (downloading torch takes a few minutes):

```bash
docker build --progress=plain -t stage2-sandbox-check .
docker run --rm --network none stage2-sandbox-check python -c "import numpy, pandas, sklearn, torch, torchvision; print('ok')"
```

Don't press Ctrl+C during the build: a `CANCELED ... context canceled` message means the build was interrupted, not that it failed.

### 3. Get API keys and model access

- **Hugging Face token:** from https://huggingface.co/settings/tokens
- **Tavily key** (for web search): from https://tavily.com (free tier available)
- **Enable inference providers** on Hugging Face: https://huggingface.co/settings/inference-providers
- **Gated models** (Llama, Gemma): accept the license on the model's Hugging Face page with the same account as your token.

### 4. Set the keys

Either in `~/.bashrc` (then open a new terminal or run `source ~/.bashrc`):

```bash
export TAVILY_API_KEY=<Tavily api key>
export HF_API_KEY=<hf api key>
export HF_BASE_URL=https://router.huggingface.co/v1
```

Or in a `.env` file in this folder, which Inspect reads automatically:

```
TAVILY_API_KEY=<Tavily api key>
HF_API_KEY=<hf api key>
HF_BASE_URL=https://router.huggingface.co/v1
```

`.env` contains secrets: it is listed in `.gitignore`, never commit it.

## How to run an experiment using Hugging Face models

```bash
cd stage_2
uv run inspect eval code_example.py --model openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct
```

`openai-api/hf/` at the start of the model name means the model runs on Hugging Face's servers and the weights
are **not** downloaded. (`hf/<model>` without `openai-api/` would download the weights and run the model locally.)

Useful options:
- `--limit 1`: only run the first task (for testing)
- `--time-limit 600`: stop each task after 600 seconds instead of letting it hang

### Choosing a model

The model must be served by one of your enabled providers **with tool calling**, because the agent works through tools.
To list which models your account can use, with each provider and whether it supports tools
(here filtered for Qwen; change `'qwen'` to e.g. `'gemma'`, `'llama'`, `'gpt-oss'`):

```bash
curl -s https://router.huggingface.co/v1/models -H "Authorization: Bearer $HF_API_KEY" \
  | python3 -c "
import json, sys
for m in json.load(sys.stdin)['data']:
    if 'qwen' in m['id'].lower():
        print(m['id'], ' '.join(f\"{p.get('provider')}(tools={p.get('supports_tools', '?')})\" for p in m.get('providers', [])))"
```

To force a specific provider, add `:<provider>` to the model name, e.g. `--model openai-api/hf/<model id>:<provider>`.

### Models tried so far (with the Claude Code agent)

This is an infrastructure check: which models can be called through Inspect + `claude_code()`.
A model counts as **callable** if the agent ran and the model responded; how well it did the task is not graded yet.
(See also `models.txt`.) Use each with `--model openai-api/hf/<model>`.

**Callable:**

| Model | 
|---|---|
| `Qwen/Qwen3-Coder-30B-A3B-Instruct` |
| `google/gemma-4-31B-it` |
| `openai/gpt-oss-120b` |
| `meta-llama/Llama-3.3-70B-Instruct` |

**Not callable:**

| Model | Why |
|---|---|
| `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | Its only provider on Hugging Face (Parasail) returns an error (`list object has no element 0`) for Claude Code's requests. A provider bug, not a model limitation. |
| `meta-llama/Llama-3.1-8B-Instruct` | Responds, but Claude Code overwhelms the small model: broken tool calls (e.g. `web_search` with no query).
Provider availability changes over time: if a model that worked before fails, re-run the command above to check.

## Viewing results

Files (code, predictions, trace) are saved under `outputs/`.

To view the status of the tasks, launch the trace viewer by running:

```bash
uv run inspect view
```

Open a run, then a sample:
- **Scoring** tab: there are two scorers.
  - `model_graded_qa`: whether the agent achieved the `target` specified in `dataset.json`, as judged by a grader model
    (by default the same model as the agent; set another with `--model-role grader=<model>`). It judges the agent's
    final message, not the files it wrote, so check the saved code yourself.
  - `save_workspace`: not a real score (always 0); its explanation says where the outputs were saved.
- **Messages** tab: the conversation (what the agent did).
- **Transcript** tab: the full timeline, including raw model calls.

## Troubleshooting

- **`[claude-code:unrecognized_model]`**: despite the name, this usually means the model provider refused the request.
  Open the run in `inspect view`, go to the Transcript tab and look at the model calls for the real error
  (e.g. model not served by your providers, or no tool support). Then try another model or provider.
- **`No HF_BASE_URL defined in the environment`**: the keys are not set in this terminal (see step 4).
- **`pip install` fails inside the container / `Temporary failure in name resolution`**: the container has no internet.
  Add the package to the `Dockerfile` instead.
- **`permission denied ... docker.sock`**: see step 2.
