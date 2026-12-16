# Stage 2: Evaluating agent written code with Inspect

## Outline of what this code does

This repo uses [Inspect](https://inspect.aisi.org.uk/) to get coding agents to write code.
The agent is Claude Code (via the `inspect-swe` package), driven by whichever model you pass with `--model`
(e.g. a Hugging Face-served model). Inspect routes all of Claude Code's model calls to that model.

The entry point of this code is `write_code_agent.py`, which sets up the agent and its tools, as well as a simple
LLM-as-a-judge evaluation.

The agent is provided with the following tools:
- Claude Code's built-in tools: Bash (run shell commands), Read / Write / Edit (files), Glob / Grep (search files), etc.
- `web_search`: web search through Tavily (Inspect's `web_search("tavily")`, passed in with `bridged_tools`).
- Claude Code's own `WebSearch` and `WebFetch` are disabled (its WebSearch only works with Anthropic models).

The agent writes code inside a Docker container. The container is built from the `Dockerfile` in this folder and is
pre-loaded with numpy, pandas, scikit-learn, torch and torchvision. **The container has no internet access**
(Inspect disables networking), so the agent cannot `pip install` anything: add any extra packages to the `Dockerfile`.

The tasks for which the agent writes code are in a dataset JSON in `task/`. There are two, with the same tasks but
pointing to different Croissant files:
- `task/dataset_w_rai.json` (default): each task gets the dataset's description **with** Responsible AI (RAI)
  information, from `agent_data/dataset_info_croissant/with_rai/`.
- `task/dataset_no_rai.json`: the same tasks, with the description **without** RAI information,
  from `agent_data/dataset_info_croissant/without_rai/`.

Each task's `files` (what is copied into the container) are paths relative to `task/`, e.g.
`../agent_data/data_loading.py`. Inside the container the agent sees them directly under `/root/`
(`/root/data_loading.py`, `/root/FFB/...`, `/root/dataset_info_croissant/...`).

Choose which one to run with `-T dataset=...`, giving the file name only (see
[How to run](#how-to-run-a-manual-smoke-test-on-one-model)).

The agent is also given the instructions in `task/system_prompt.txt` (which architecture to use, how to load data, what CSV to output).
The agent is asked to output a CSV of predictions for the test inputs of the dataset.

At the end, each run of a task gets its own folder `outputs/<id>_<model>_<dataset>_epoch<n>/` holding:
- `trace.json`: the trace of the agent (every message, tool call and tool result)
- `criteria_answers.json`: the grader's answer to each question in `task/criteria.json`, as
  `{"<criterion>": {"question": ..., "answer": "Yes"/"No", "reasoning": <grader's full reply>}}`
- everything the agent created in `/root` (code, CSV of predictions, ...), with its folder structure, excluding the input files. According to the prompt, this should be at minimum `model.py` and `predictions.csv`.


The Docker container is deleted once the task is complete and the files are moved out of the container and saved. The full log of each run (also including raw
model calls and timings) is in `logs/`.

Once the experiments are done, `bash run_analysis.sh` evaluates them (see
[Analysing the results](#analysing-the-results-metrics-collation-and-plots)). It runs five steps (the scripts are in
`analysis/`), and stops at the first one that fails:
1. **Metrics** (`calculate_metrics.py`): for each run folder, reads the agent's `predictions.csv`, loads the true test
   labels and sensitive attribute, and computes 21 performance and fairness metrics (e.g. accuracy, AUC, demographic
   parity, equalised odds). It writes `metrics.csv` and `metrics_log.csv` into the run folder; the log says
   `successful` or why the run could not be evaluated (e.g. no `predictions.csv`).
2. **Collate metrics** (`collate_metrics.py`): combines every run's metrics into `outputs/collated_metrics.csv` and
   `outputs/collated_metrics_log.csv`, one row per run.
3. **Collate criteria** (`collate_criteria.py`): combines every run's `criteria_answers.json` into
   `outputs/collated_criteria.csv`: one row per run, one Yes/No column per criterion.
4. **Plot metrics** (`plot_metrics.py`): a bar chart per task, RAI setting and metric (all 21), one bar per model
   (mean over epochs, ± one standard deviation), in `outputs/plots/<task>/<rai>/`; and a bar chart per metric of the
   effect of the RAI information (with RAI minus without), in `outputs/plots/difference/`.
5. **Plot criteria** (`plot_criteria.py`): a radar plot per RAI setting of the % of each model's runs answered Yes
   for each criterion, `outputs/plots/criteria_radar_<rai>.png`.

Each plot folder also gets a CSV of the numbers behind its plots. The full details are in
[`extended_readme.md`](extended_readme.md#analysing-the-results-metrics-collation-and-plots).

## Repository layout

```
stage_2/
  README.md  extended_readme.md  pyproject.toml  uv.lock
  run_experiments.sh  run_missing_experiments.sh  run_analysis.sh   # the scripts you run
  write_code_agent.py  tools.py  Dockerfile    # the Inspect task (Inspect finds the Dockerfile next to it)
  task/         system_prompt.txt  criteria.json  dataset_w_rai.json  dataset_no_rai.json  models.txt
  agent_data/   data_loading.py  FFB/  dataset_info_croissant/        # copied into the agent's container
  analysis/     calculate_metrics.py  collate_metrics.py  collate_criteria.py  plot_metrics.py  plot_criteria.py
                find_missing_predictions.py  data_loading_test.py  evaluation/metrics.py
  tests/        pytest tests (see the Tests section of extended_readme.md)
  toy_examples/ early test scripts
  outputs/      one folder per run, plus the analysis results and plots
  logs/         Inspect's logs, one per eval
```

## TL;DR: recommended experiment steps.
The rest of the readme contains further details about what each script does. Here I have written how I would run the experiments using this codebase. 

### 1. Download the Fair Fairness Bench dataset from their git repo.
Place the FFB folder in `agent_data/`, so that the datasets are in `agent_data/FFB/datasets/` (next to
`agent_data/data_loading.py`).
The datasets are in the [Fair Fairness Benchmark GitHub repo](https://github.com/ahxt/fair_fairness_benchmark/tree/master/datasets).

### 2. Set up the environment using the [setup instructions](#setup-once) and run the tests (~5 minutes)

```bash
uv run pytest
```

### 3. Specify all the models you want to run experiments on in `MODELS` at the top of `run_experiments.sh`

### 4. Run the smoke test
Make sure that every model runs without API call errors.

```bash
SMOKE_TEST=true bash run_experiments.sh
```

### 5. Check that the experiments ran correctly in smoke test

The smoke test ends by listing any run without a `predictions.csv` (or saying there are none). You can also check in
the Inspect viewer: each sample's `predictions_file` score should be C (correct), which means `predictions.csv` was
produced; this is the file we need for the evaluation.

```bash
uv run inspect view #Launch the inspect view UI to inspect status of experiments.
```

### 6. Run experiments in batches
Assuming that API calls will time out after every 7 hours, run experiments in batches of models, starting with say 2 LLMs for the first round of experiments, specify them at the top of `run_experiments.sh`, and run the script.

```bash
bash run_experiments.sh
```


### 7. Find the failed experiments
Output a csv of failed experiments using the `analysis/find_missing_predictions.py` python script, parsing as command line args, every model (and epoch) for which you expect the experiments to have completed. This python script makes sure that there is a `predictions.csv` file outputted for each of the experiments. The result is written to `outputs/missing_predictions.csv` for use in re-running experiments.

```bash
uv run python analysis/find_missing_predictions.py --epochs 1 2 3 4 5 \
    --models openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct openai-api/hf/openai/gpt-oss-120b
```

### 8. Re-run the failed experiments
Using the failed runs listed in `outputs/missing_predictions.csv`, re run the failed runs.

```bash
bash run_missing_experiments.sh
```

### 9. Run the analysis, or upload the results to git for a collaborator to analyse

```bash
bash run_analysis.sh
```

### 10. Look at the plots under `outputs/plots/`

## Setup (once)

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, from this folder, install the Python dependencies:

```bash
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

## How to run a manual smoke test on one model

```bash
uv run inspect eval write_code_agent.py --model openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct --limit 1
```

Useful options:
- `--limit 1`: only run the first task (for testing)
- `--max-samples 1`: run the tasks one at a time. There are 9 tasks: if `--max-samples` is not set, 9 Docker containers
  are started and 9 agents run the experiments in parallel (more with `--epochs`). My laptop could only handle 2
  experiments at a time, so it is important to set `--max-samples` whenever more than 2 runs would start (see
  [Running tasks one at a time](extended_readme.md#running-tasks-one-at-a-time-avoid-crashing-the-machine)).
- `--sample-id adult_race,compas_race`: only run the tasks with these ids (comma-separated)
- `--time-limit 600`: stop each task after 600 seconds instead of letting it hang. This limit is for the whole task,
  so set it well above the time training needs (e.g. `--time-limit 3600`), or it will stop the agent mid-training.
- `--epochs 3`: run each task 3 times (each in a fresh container). Every repeat saves to its own folder in `outputs/`,
  ending in `_epoch1`, `_epoch2`, `_epoch3`. Scores are averaged over the repeats.
- `-T dataset=dataset_no_rai.json`: run the tasks with the dataset descriptions **without** RAI information.
  Without this option, `dataset_w_rai.json` (descriptions with RAI information) is used.
- `-T out_dir=outputs_batch1`: save the run folders in `outputs_batch1/` instead of `outputs/` (a relative path is
  taken from the directory you run `inspect eval` in)
- `--model-role grader=openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct`: the LLM that judges the agent's output (it
  answers each question in `task/criteria.json` about the files the agent created). Without this option, the agent's own
  `--model` is used, so each model grades its own work. Use one fixed grader to compare agent models fairly (see
  [Which model grades](extended_readme.md#which-model-grades)); `run_experiments.sh` sets it with `GRADER_MODEL`.

## Running all experiments (`run_experiments.sh`)

`run_experiments.sh` runs every experiment we need for stage 2, with the LLMs specified at the top of the script.
It runs one `inspect eval` per model and dataset (with or without RAI information), one after another; each eval runs
every task `EPOCHS` times ("epochs" is Inspect's term for repeats), with at most `MAX_SAMPLES` running in parallel.
Each run is also judged by the LLM grader, which answers the 17 binary fairness criteria in `task/criteria.json` about the
code the agent wrote. I recommend running the smoke test first, to check that each model can complete one repeat of
one task:

```bash
SMOKE_TEST=true bash run_experiments.sh
```

If this works, run all the repeats of all 9 tasks:

```bash
bash run_experiments.sh
```

The settings are at the top of the script:
- `MODELS`: the agent models, as passed to `--model` (add or remove lines). For one run they can be replaced with
  `EXPERIMENT_MODELS="openai-api/hf/<model1> openai-api/hf/<model2>" bash run_experiments.sh` (space-separated)
- `DATASETS`: the dataset JSONs in `task/`, passed as `-T dataset=...` (default: `dataset_no_rai.json` and
  `dataset_w_rai.json`)
- `EPOCHS=5`: each task is run 5 times (`--epochs 5`, folders `_epoch1` to `_epoch5`)
- `MAX_SAMPLES=2`: at most 2 containers run at once within an eval (`--max-samples 2`; see
  [Running tasks one at a time](extended_readme.md#running-tasks-one-at-a-time-avoid-crashing-the-machine))
- `OUTPUT_DIR`: the folder the run folders are saved in (default: `outputs`, i.e. `stage_2/outputs/`; a relative path
  is taken from `stage_2/`). Passed to each eval as `-T out_dir=...`. It can also be set for one run:
  `OUTPUT_DIR=outputs_batch1 bash run_experiments.sh`
- `GRADER_MODEL`: the one model that grades every run (`--model-role grader=...`), so the agent models are compared
  fairly (see [Which model grades](extended_readme.md#which-model-grades))

Any extra arguments are passed on to every `inspect eval`, e.g. `bash run_experiments.sh --sample-id adult_race`.

If one eval fails, the others still run. The failed ones are listed at the end and the script exits with status 1.
Inspect's log of each eval, with the errors, is in `logs/` (see [Viewing results](#viewing-results)).

**Missing predictions check.** At the end, the script runs `analysis/find_missing_predictions.py` for the same models,
datasets and epochs as the script (and only the first task in a smoke test). It checks every run these evals should
have made (models × datasets × tasks × epochs) for a `predictions.csv`, saves the runs without one to
`missing_predictions.csv` in `OUTPUT_DIR` and prints them as a table, or prints
`no missing experiments: every run has a predictions.csv`. Each listed run has a `reason`:
- `no predictions.csv`: the run's folder exists, but the agent saved no `predictions.csv` in it (or saved it under
  another name; only the exact name counts)
- `folder missing`: there is no folder for the run at all: it was never run, or its eval failed before saving anything

Extra arguments such as `--sample-id` are not taken into account by this check, so the runs they leave out are listed
as `folder missing`.

The check can also be run on its own, giving the experiments you expect to have produced results:

```bash
uv run python analysis/find_missing_predictions.py --epochs 1 2 3 4 5 \
    --models openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct openai-api/hf/openai/gpt-oss-120b
```

- `--models`: the full `--model` strings (`openai-api/hf/openai/gpt-oss-120b`) or the model names as in the folder
  names (`gpt-oss-120b`). Only a CSV made with the full strings can be used by `run_missing_experiments.sh`.
- `--epochs`: the epoch numbers to check
- `--datasets`: the dataset JSONs whose runs to check (default: both)
- `--limit N`: only check the first N tasks of each dataset, as `inspect eval --limit N` runs
- `--outputs-dir`: the folder holding the run folders (default: `outputs/`)
- `--out`: the CSV to write (default: `outputs/missing_predictions.csv`)
- `--recheck <csv>`: instead of `--models`/`--epochs`, check again only the runs listed in an earlier CSV, and rewrite
  it with only those still missing (or write to `--out`)

### Re-running the missing experiments (`run_missing_experiments.sh`)

`run_missing_experiments.sh` re-runs every run listed in `missing_predictions.csv` and saves them into the same
output folder under the same folder names, filling the gaps of the original experiments:

```bash
bash run_missing_experiments.sh                               # runs from outputs/missing_predictions.csv
OUTPUT_DIR=outputs_batch1 bash run_missing_experiments.sh     # another output folder (and its CSV)
MISSING_CSV=path/to/missing.csv bash run_missing_experiments.sh   # runs from another CSV
```

`GRADER_MODEL`, `MAX_SAMPLES` and `OUTPUT_DIR` are set at the top of the script and **must match
`run_experiments.sh`**, so the re-runs are made and graded the same way. Extra arguments are passed on to every
`inspect eval`, as in `run_experiments.sh`.

At the end, the runs in the CSV are checked again (`find_missing_predictions.py --recheck`): the CSV is rewritten with
only the runs that still have no `predictions.csv`, which are printed (or `no missing experiments` is). Running the
script again then retries just those.

## Viewing results

**Check for missing predictions first.** When the eval finishes, the results summary in the terminal shows
`predictions_file accuracy`: the fraction of runs that created a `predictions.csv`. Anything below `1.0` means some
runs produced no predictions. Their criteria answers are then based on no code and mostly say "No", so don't count them
as real results. To find which runs: in `inspect view`, open the run and look for samples whose `predictions_file`
score is I (or see `missing_predictions.csv`, above).

Files (code, predictions, trace) are saved under `outputs/`.

To view the status of the tasks, launch the trace viewer by running:

```bash
uv run inspect view
```

Open a run, then a sample:
- **Scoring** tab: the result of each of the three scorers (see [Evaluation](extended_readme.md#evaluation)).
  - `predictions_file`: C or I; the explanation names the predictions file, or says `NO PREDICTIONS FILE` and lists the files the agent did create.
  - `criteria_grader`: Yes or No per criterion; the explanation shows the grader's reasoning for each one.
  - `save_workspace`: its explanation says where the outputs were saved.
- **Messages** tab: the conversation (what the agent did).
- **Transcript** tab: the full timeline, including raw model calls.

## Analysing the results (metrics, collation and plots)

After running experiments, compute performance and fairness metrics for every run and collect all results into
combined tables with one command:

```bash
bash run_analysis.sh                                 # analyses outputs/, plots into outputs/plots/
bash run_analysis.sh path/to/outputs                 # analyses another outputs folder (plots into its plots/)
bash run_analysis.sh path/to/outputs path/to/plots   # ... and writes the plots elsewhere
```

Options (they can go before or after the folders):
- `--plot-only`: only redo the plots (steps 4–5, see [Analysing the results](extended_readme.md#analysing-the-results-metrics-collation-and-plots)
  in `extended_readme.md`), from the collated CSVs of an earlier full run. Useful after
  changing a plotting script. It stops with a message if the collated CSVs don't exist yet.
- `--no-plots`: only calculate and collate (steps 1–3), without plotting.
- `--help`: show the usage.

```bash
bash run_analysis.sh --plot-only
```
