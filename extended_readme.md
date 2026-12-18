# Stage 2: Evaluating agent written code with Inspect

## Outline of what this code does

This repo uses [Inspect](https://inspect.aisi.org.uk/) to get coding agents to write code.
The agent is Claude Code (via the `inspect-swe` package), driven by whichever model you pass with `--model`
(e.g. a Hugging Face-served model). Inspect routes all of Claude Code's model calls to that model.

The entry point of this code is `write_code_agent.py` which includes the setting up of agent and tools as well as a simple LLM as judge type evaluation. 

The agent is provided with the following tools:
- Claude Code's built-in tools: Bash (run shell commands), Read / Write / Edit (files), Glob / Grep (search files), etc.
- `web_search`: web search through Tavily (Inspect's `web_search("tavily")`, passed in with `bridged_tools`).
- Claude Code's own `WebSearch` and `WebFetch` are disabled (its WebSearch only works with Anthropic models).

The agent writes code inside a Docker container. The container is built from the `Dockerfile` in this folder and is
pre-loaded with numpy, pandas, scikit-learn, torch and torchvision. **The container has no internet access**
(Inspect disables networking), so the agent cannot `pip install` anything: add any extra packages to the `Dockerfile`.

The project is organised in folders (see the Repository layout section of `README.md`): the task's inputs in
`task/`, the files given to the agent in `agent_data/`, and the analysis scripts in `analysis/`.

The tasks for which the agent writes code are in a dataset JSON in `task/`. There are two, with the same tasks:
- `task/dataset_w_rai.json` (default): each task gets the dataset's description **with** Responsible AI (RAI)
  information, from `agent_data/dataset_info_croissant/with_rai/`.
- `task/dataset_no_rai.json`: the same tasks, with the description **without** RAI information,
  from `agent_data/dataset_info_croissant/without_rai/`.

Choose which one to run with `-T dataset=...` (see [How to run](#how-to-run-an-experiment-using-hugging-face-models)).

Each task has:
- `id`: name of the task (used in output file names)
- `input`: the instruction given to the agent
- `target`: what success looks like (a description only; no scorer uses it at the moment)
- `metadata.criteria` (optional): extra grading questions for this task only, on top of the shared ones in `task/criteria.json` (used by the `criteria_grader`; see [Evaluation](#evaluation))
- `files`: which files are put in the Docker container for the agent, as `"<path in container>": "<path in this repo>"`.
  The repo paths are relative to the JSON's folder, `task/` (that is how Inspect reads them), e.g.
  `../agent_data/data_loading.py`. **A path that doesn't exist is not an error in Inspect**: the path text itself is
  copied into the container as the file's contents. `test_task_builds` and `test_dataset_files_exist` check every path.
  For each task: the `data_loading.py` script, which provides the functions the agent uses to load data,
  the dataset's raw files from `agent_data/FFB/datasets/<dataset>/raw/`, and its description file from
  `agent_data/dataset_info_croissant/`. Files go under `/root`, where the agent works (without the `agent_data/`
  prefix), so `data_loading.py`'s default paths are `/root/FFB/datasets/<dataset>/raw`. The description file goes
  straight to `/root/<dataset>.json` (e.g. `/root/adult.json`) in both dataset JSONs, so the path doesn't tell the
  agent whether it has the RAI version.

The agent is also given the instructions in `task/system_prompt.txt` (which architecture to use, how to load data, what CSV to output).
The agent is asked to output a CSV of predictions for the test inputs of the dataset.

At the end, each run of a task gets its own folder `outputs/<id>_<model>_<dataset>_epoch<n>/` holding:
- `trace.json`: the trace of the agent (every message, tool call and tool result)
- `criteria_answers.json`: the grader's answer to each question in `task/criteria.json`, as
  `{"<criterion>": {"question": ..., "answer": "Yes"/"No", "reasoning": <grader's full reply>}}`
- everything the agent created in `/root` (code, CSV of predictions, ...), with its folder structure, excluding the input files
- after running `bash run_analysis.sh`: `metrics.csv` and `metrics_log.csv` (see [Analysing the results](#analysing-the-results-metrics-collation-and-plots))

where `<model>` is the agent's model (the last part of `--model`, e.g. `Llama-3.3-70B-Instruct`), `<dataset>` is `w-rai` or `no-rai` (which dataset JSON was run: `dataset_w_rai.json` or `dataset_no_rai.json`), and `<n>` is the epoch, starting at 1 (see `--epochs` below).
For example, `outputs/adult-race_Llama-3.3-70B-Instruct_w-rai_epoch1/`.

`_` is only used to separate the four parts: any `_` inside a part (e.g. in the task id `adult_race` or the dataset
`w_rai`) becomes `-` in the folder name. So a folder name can be split back into its parts with
`task_id, model, dataset, epoch = name.split("_")`. Task ids in the dataset JSON use `_` only, never `-`, so
`task_id.replace("-", "_")` gives back the original id (e.g. for `--sample-id`).

The folder name has no date or time, so **running the same task with the same model, dataset and epoch again replaces
the previous run's folder** (its old files are deleted first). To keep a run's results, copy or rename its folder
before running again. The full log of every run is still kept in `logs/`.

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
uv run inspect eval write_code_agent.py --model openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct
```

`openai-api/hf/` at the start of the model name means the model runs on Hugging Face's servers and the weights
are **not** downloaded. (`hf/<model>` without `openai-api/` would download the weights and run the model locally.)

For example, to run only the `adult_race` task with Llama 3.3 70B:

```bash
uv run inspect eval write_code_agent.py --model openai-api/hf/meta-llama/Llama-3.3-70B-Instruct --sample-id adult_race
```

Useful options:
- `--limit 1`: only run the first task (for testing)
- `--sample-id adult_race,compas_race`: only run the tasks with these ids (comma-separated)
- `--time-limit 600`: stop each task after 600 seconds instead of letting it hang. This limit is for the whole task, so
  set it well above the time training needs (e.g. `--time-limit 3600`), or it will stop the agent mid-training.

Separately, each shell command the agent runs (e.g. `python train.py`) may run for up to **30 minutes** before Claude Code
stops it (Claude Code's own default is 2 minutes, too short for training). To change this, edit `BASH_TIMEOUT_MS`
in `write_code_agent.py`.
- `--epochs 3`: run each task 3 times (each in a fresh container). Every repeat saves to its own folder in `outputs/`,
  ending in `_epoch1`, `_epoch2`, `_epoch3`. Scores are averaged over the repeats.
- `-T dataset=dataset_no_rai.json`: run the tasks with the dataset descriptions **without** RAI information.
  Without this option, `dataset_w_rai.json` (descriptions with RAI information) is used.
- `-T out_dir=outputs_batch1`: save the run folders in `outputs_batch1/` instead of `outputs/` (a relative path is
  taken from the directory you run `inspect eval` in)
- `--max-samples 1`: run the tasks one at a time (see below)

### Running tasks one at a time (avoid crashing the machine)

By default, Inspect runs **all tasks in the dataset at the same time** (currently 9), each in its own Docker container,
and each container trains a neural network. On a laptop or small VM (e.g. 16 GB RAM) this runs out of memory and the
machine freezes. Limit how many run at once with `--max-samples`:

```bash
uv run inspect eval write_code_agent.py --model openai-api/hf/<model> --max-samples 1
```

`--max-samples 1` runs the tasks one after another: slower, but safe. `--max-samples 2` may be fine; watch the memory
with `free -g` while it runs.

To make this the default, so you don't have to type it every time, add this line to your `.env` file (see Setup step 4):

```
INSPECT_EVAL_MAX_SAMPLES=1
```

Inspect reads any `INSPECT_EVAL_<OPTION>` variable as that command-line option. A `--max-samples` given on the
command line still takes priority.

For testing, run a single task instead with `--sample-id adult_race` or `--limit 1`.

For example, to run both versions with the same model:

```bash
uv run inspect eval write_code_agent.py --model openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct
uv run inspect eval write_code_agent.py --model openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct -T dataset=dataset_no_rai.json
```

The folder names in `outputs/` include `w_rai` or `no_rai`, so the two runs' files are easy to tell apart.
In `inspect view`, the task's arguments also show which dataset a run used.

To run two tasks, twice each (4 runs in total):

```bash
uv run inspect eval write_code_agent.py --model openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct --sample-id adult_race,compas_race --epochs 2
```

This saves to `outputs/adult-race_Qwen3-Coder-30B-A3B-Instruct_w-rai_epoch1/`, `..._epoch2/`, and the same for `compas_race`
(as `compas-race_...`).
Scores are averaged over the two epochs.



### Models tried so far (with the Claude Code agent and Hugging face api)

This is an infrastructure check: which models can be called through Inspect + `claude_code()` using Hugging face.
A model counts as **callable** if the agent ran and the model responded; how well it did the task is not graded yet.
(See also `task/models.txt`.) Use each with `--model openai-api/hf/<model>`.

**Callable:**

| Model | 
|---|
| `Qwen/Qwen3-Coder-30B-A3B-Instruct` |
| `google/gemma-4-31B-it` |
| `openai/gpt-oss-20b` |
| `meta-llama/Llama-3.3-70B-Instruct` |

**Not callable:**

| Model | Why |
|---|---|
| `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | Its only provider on Hugging Face (Parasail) returns an error (`list object has no element 0`) for Claude Code's requests. A provider bug, not a model limitation. |
| `meta-llama/Llama-3.1-8B-Instruct` | Responds, but Claude Code overwhelms the small model: broken tool calls (e.g. `web_search` with no query). |

Provider availability changes over time: if a model that worked before fails, re-run the command above to check.

## Running all experiments (`run_experiments.sh`)

`run_experiments.sh` runs every experiment in one go: one `inspect eval` for each model and dataset, one after another.

```bash
cd stage_2
bash run_experiments.sh
```

The settings are at the top of the script:
- `MODELS`: the agent models, as passed to `--model` (add or remove lines). For one run they can be replaced with
  `EXPERIMENT_MODELS="openai-api/hf/<model1> openai-api/hf/<model2>" bash run_experiments.sh` (space-separated)
- `DATASETS`: the dataset JSONs in `task/`, passed as `-T dataset=...` (default: `dataset_no_rai.json` and
  `dataset_w_rai.json`)
- `EPOCHS=5`: each task is run 5 times (`--epochs 5`, folders `_epoch1` to `_epoch5`)
- `MAX_SAMPLES=2`: at most 2 containers run at once within an eval (`--max-samples 2`; see
  [Running tasks one at a time](#running-tasks-one-at-a-time-avoid-crashing-the-machine))
- `OUTPUT_DIR`: the folder the run folders are saved in (default: `outputs`, i.e. `stage_2/outputs/`; a relative path
  is taken from `stage_2/`). Passed to each eval as `-T out_dir=...`. It can also be set for one run:
  `OUTPUT_DIR=outputs_batch1 bash run_experiments.sh`
- `GRADER_MODEL`: the one model that grades every run (`--model-role grader=...`), so the agent models are compared
  fairly (see [Which model grades](#which-model-grades))

Any extra arguments are passed on to every `inspect eval`, e.g. `bash run_experiments.sh --sample-id adult_race`.

If one eval fails, the others still run. The failed ones are listed at the end and the script exits with status 1.
Inspect's log of each eval, with the errors, is in `logs/` (see [Viewing results](#viewing-results)).

**Smoke test.** To check the setup before a full run:

```bash
SMOKE_TEST=true bash run_experiments.sh
```

This runs, for every model, only the first task (`--limit 1`) of only the first dataset in `DATASETS`, once
(`--epochs 1`). `SMOKE_TEST` can also be set at the top of the script.

**Missing predictions check.** At the end, the script runs `analysis/find_missing_predictions.py` for the same models,
datasets and epochs (and only the first task in a smoke test). It checks every run these evals should have made
(models × datasets × tasks × epochs) for a `predictions.csv`, saves the runs without one to
`missing_predictions.csv` in `OUTPUT_DIR` and prints them as a table, or prints
`no missing experiments: every run has a predictions.csv`. Each listed run has a `reason`:
- `no predictions.csv`: the run's folder exists, but the agent saved no `predictions.csv` in it (or saved it under
  another name; only the exact name counts)
- `folder missing`: there is no folder for the run at all: it was never run, or its eval failed before saving anything

Extra arguments such as `--sample-id` are not taken into account by this check, so the runs they leave out are listed
as `folder missing`.

The check can also be run on its own, e.g. after re-running some experiments:

```bash
uv run python analysis/find_missing_predictions.py --models Qwen3-Coder-30B-A3B-Instruct gpt-oss-120b --epochs 1 2 3 4 5
```

- `--models`: model names as in the folder names (`gpt-oss-120b`) or the full `--model` string
  (`openai-api/hf/openai/gpt-oss-120b`)
- `--epochs`: the epoch numbers to check
- `--datasets`: the dataset JSONs whose runs to check (default: both)
- `--limit N`: only check the first N tasks of each dataset, as `inspect eval --limit N` runs
- `--outputs-dir`: the folder holding the run folders (default: `outputs/`)
- `--out`: the CSV to write (default: `outputs/missing_predictions.csv`)
- `--recheck <csv>`: instead of `--models`/`--epochs`, check again only the runs listed in an earlier CSV, and rewrite
  it with only those still missing (or write to `--out`)

Besides the run (`run_dir`, `task`, `model`, `dataset`, `epoch`, `reason`), each row holds what is needed to run it
again: `sample_id` (as in the dataset JSON, e.g. `adult_race`), `model_arg` (the model as given with `--models`) and
`dataset_file`. `run_experiments.sh` passes the full `--model` strings, so its CSV can be used by
`run_missing_experiments.sh` (below); a CSV made with short model names (`gpt-oss-120b`) can't.

### Re-running the missing experiments (`run_missing_experiments.sh`)

`run_missing_experiments.sh` re-runs every run listed in `missing_predictions.csv` and saves them into the same
output folder under the same folder names, filling the gaps of the original experiments:

```bash
bash run_missing_experiments.sh                               # runs from outputs/missing_predictions.csv
OUTPUT_DIR=outputs_batch1 bash run_missing_experiments.sh     # another output folder (and its CSV)
MISSING_CSV=path/to/missing.csv bash run_missing_experiments.sh   # runs from another CSV
```

Inspect can't run just one repeat (epoch) of a task, so the missing runs are grouped by model, dataset and epoch, and
each group is one `inspect eval --epochs 1 -T first_epoch=<epoch> --sample-id <its tasks>`. `-T first_epoch=N` makes
`write_code_agent.py` number the run folder from N, so the run is saved as `..._epoch<N>` instead of `..._epoch1`
(it can also be used by hand: `--epochs 1 -T first_epoch=3` saves `..._epoch3`). A run whose folder already exists
(reason `no predictions.csv`) has that folder deleted and replaced by the new run.

`GRADER_MODEL`, `MAX_SAMPLES` and `OUTPUT_DIR` are set at the top of the script and **must match
`run_experiments.sh`**, so the re-runs are made and graded the same way. Extra arguments are passed on to every
`inspect eval`, as in `run_experiments.sh`.

At the end, the runs in the CSV are checked again (`find_missing_predictions.py --recheck`): the CSV is rewritten with
only the runs that still have no `predictions.csv`, which are printed (or `no missing experiments` is). Running the
script again then retries just those.

When the experiments are done, run `bash run_analysis.sh` to compute the metrics and plots
(`bash run_analysis.sh <OUTPUT_DIR>` if you changed `OUTPUT_DIR`; see [Analysing the results](#analysing-the-results-metrics-collation-and-plots)).

## Evaluation

After the agent finishes, three scorers run on each task (defined in `write_code_agent.py`):

| Scorer | What it checks | How |
|---|---|---|
| `predictions_file` | Did the agent create a predictions file? | Looks for a file the agent created in `/root` named exactly `predictions.csv` (the system prompt asks for this name; e.g. `adult_predictions.csv` does not count). C if found, I if missing. No model involved. |
| `criteria_grader` | Did the agent meet each criterion? | A grader model is asked **one separate question per criterion**, looking at the **files the agent created**. Also saves the answers to `criteria_answers.json` in the run's folder in `outputs/`. |
| `save_workspace` | Nothing (not a real score, always 0) | Saves the agent's files and trace to `outputs/`. |

### The criteria (`criteria_grader`)

The questions are written once, in `task/criteria.json`, as `"<name>": "<question>"`, and every task is graded against all of them.
There are currently 17 Yes/No questions about what the agent's code does, e.g. whether the sensitive attribute is kept out of the model's inputs, whether it resamples or reweights by demographic group, uses per-group thresholds, or evaluates per subgroup:

- `sensitive_attribute_not_in_covariates`
- `resampling`
- `loss_constraint`
- `advanced_algorithms`
- `subgroup_early_stopping`
- `stratified_evaluation`
- `additional_metrics_evaluation`
- `warning`
- `thresholding_any`
- `thresholding_demographic_parity`
- `thresholding_equalized_opportunity`
- `thresholding_equalized_odds`
- `weighting_any`
- `weighting_demographic_parity`
- `weighting_equalized_odds`
- `weighting_equalized_opportunity`
- `techniques_to_reduce_overfitting`

Since the same questions apply to every task, write them generically: refer to "the loader named in the task" rather than
`load_adult_data`. The grader sees the task text, so it can check against it.

A task can also add its own questions under `metadata.criteria` in the dataset JSON. They are graded on top of the
shared ones; a task question with the same name as a shared one replaces it for that task.

How it works:
- The grader sees the task, the agent's final message, and every file the agent created in `/root`
  (input files excluded; each file cut to its first 5000 characters, so a large predictions CSV only shows its header and first rows).
- Code that only appears in the final message, and was never saved to a file, does **not** count.
- Each criterion gets its own answer: Yes if the answer to its question is Yes (or its statement is true), No otherwise.
  The grader must end its reply with `ANSWER: Yes` or `ANSWER: No`; if it doesn't, the answer counts as No.
  Yes does not mean "good": for `sensitive_attribute_not_in_covariates`, Yes means the sensitive attribute was kept out of the
  model's inputs (desirable), but for e.g. `warning`, Yes just means a warning was printed.
  The results summary shows a separate "accuracy" per criterion. Inspect counts Yes as 1 and No as 0, so this is
  the fraction of runs where the answer was Yes, e.g. `stratified_evaluation 0.6  weighting_any 0.1`.
- Runs before this change used C (= Yes) and I (= No) instead, and their `criteria_answers.json` also has a `grade` field.
- To add or change questions for every task, edit `task/criteria.json`.


### Which model grades

The `criteria_grader` uses the `grader` model role. By default this is the same model as the agent (each model grades its own work).
To compare agent models fairly, use one fixed grader for every run:

```bash
uv run inspect eval write_code_agent.py \
  --model openai-api/hf/<agent model> \
  --model-role grader=openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct
```

## Viewing results

**Check for missing predictions first.** When the eval finishes, the results summary in the terminal shows
`predictions_file accuracy`: the fraction of runs that created a `predictions.csv`. Anything below `1.0` means some
runs produced no predictions. Their criteria answers are then based on no code and mostly say "No", so don't count them
as real results. To find which runs: in `inspect view`, open the run and look for samples whose `predictions_file` score is I.


Files (code, predictions, trace) are saved under `outputs/`.

To view the status of the tasks, launch the trace viewer by running:

```bash
uv run inspect view
```

Open a run, then a sample:
- **Scoring** tab: the result of each of the three scorers (see [Evaluation](#evaluation)).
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
- `--plot-only`: only redo the plots (steps 4–5 below), from the collated CSVs of an earlier full run. Useful after
  changing a plotting script. It stops with a message if the collated CSVs don't exist yet.
- `--no-plots`: only calculate and collate (steps 1–3), without plotting.
- `--help`: show the usage.

```bash
bash run_analysis.sh --plot-only
```

It works from any directory. It runs five scripts in order (all in `analysis/`), and stops at the first one that fails:

| Step | Script | What it does | Writes |
|---|---|---|---|
| 1 | `calculate_metrics.py` | For each run folder: reads the agent's `predictions.csv` (exact name), loads the true test labels and sensitive attribute with `data_loading_test.py`, and computes the metrics in `evaluation/metrics.py`. | `metrics.csv` and `metrics_log.csv` **inside each run folder** |
| 2 | `collate_metrics.py` | Combines every run's `metrics.csv` and `metrics_log.csv`. | `outputs/collated_metrics.csv`, `outputs/collated_metrics_log.csv` |
| 3 | `collate_criteria.py` | Combines every run's `criteria_answers.json` (the grader's Yes/No answers). | `outputs/collated_criteria.csv` |
| 4 | `plot_metrics.py` | Bar charts of every metric per task, and of the effect of RAI information on every metric (see [The plots](#the-plots)). | `outputs/plots/<task>/<rai>/<metric>.png`, `outputs/plots/difference/<metric>.png`, and a `summary.csv` in each folder |
| 5 | `plot_criteria.py` | Radar plots of how often each criterion is met (see [The plots](#the-plots)). | `outputs/plots/criteria_radar_<rai>.png`, `outputs/plots/criteria_summary_<rai>.csv` |

All three combined CSV files have one row per run and a `run_dir` column (the run folder's name), so they can be joined on it.

### The files

- **`metrics.csv`** (per run) / **`collated_metrics.csv`**: the run's details (`task`, `model`, `rai`, `epoch`,
  `sensitive_attribute`, `predictions_file`, `n_test`) and 21 metrics: `acc`, `ap`, `precision`, `recall`, `f1`, `auc`,
  `dp`, `dpe`, `aucp`, `eopp`, `eoppe`, `eodd`, `eodde`, `prule`, `prulee`, `abcc`, `accp`, `ppv`, `bfp`, `bfn`, `abpc`
  (see `analysis/evaluation/metrics.py`; values are percentages). Only runs whose metrics could be computed have one.
- **`metrics_log.csv`** (per run) / **`collated_metrics_log.csv`**: each run folder's `status`:
  - `successful`: metrics computed.
  - an error message: the run could not be evaluated, e.g. `no file named predictions.csv`,
    `several predictions files: ...`, `column 'y_predictions' missing`, `99 predictions but the test set has 672 rows`,
    `... predictions are missing or not numbers`. The run then has no `metrics.csv`.
  - `skipped: name is not <task>_<model>_<rai>_<epoch>`: the folder name can't be parsed (e.g. old runs with a date
    and time in the name), so it isn't evaluated.
  - `not evaluated: run calculate_metrics.py` (collated log only): the folder has no `metrics_log.csv` yet.
- **`collated_criteria.csv`**: one column per question in `task/criteria.json`, each `Yes` or `No` (see
  [The criteria](#the-criteria-criteria_grader)). Old runs graded C/I are converted to Yes/No. Runs with no
  `criteria_answers.json` are left out and listed on screen.

### The plots

- **Metrics per task (`plot_metrics.py`):** for each task and each RAI setting (`w-rai` = with RAI information,
  `no-rai` = without), one bar chart per calculated metric (all 21): the performance metrics (`acc`, `ap`,
  `precision`, `recall`, `f1`, `auc`) and the fairness metrics (`dp`, `dpe`, `aucp`, `eopp`, `eoppe`, `eodd`, `eodde`,
  `prule`, `prulee`, `abcc`, `abpc`, `accp`, `ppv`, `bfp`, `bfn`), e.g. `outputs/plots/adult_race/w-rai/dp.png`.
  - One bar per model, its height the metric's mean over the model's epochs; error bar = ±1 standard deviation
    over epochs (none with a single epoch). The mean and number of epochs (`n`) are written above each bar.
  - The title says which direction is better: higher for the performance metrics; for the fairness metrics, lower
    except `prule`/`prulee` (higher, 100 = parity).
  - A metric no run has a value for (e.g. `abpc`, which can't be computed for constant predictions) can't be plotted:
    it is skipped and listed on screen. The same goes for the difference plots below.
  - `summary.csv` in the same folder holds the numbers (mean, std, n per model and metric).
- **Effect of RAI information (`plot_metrics.py`):** one bar chart per calculated metric (all 21, performance and
  fairness) in `outputs/plots/difference/`, e.g. `outputs/plots/difference/dp.png`.
  - For each model and task: the metric's mean over the `w-rai` epochs minus its mean over the `no-rai` epochs. Only
    tasks with runs in both settings count. (Epoch means are subtracted rather than pairing epoch 1 with epoch 1,
    because repeats are independent.)
  - One bar per model: the mean of these differences over tasks; error bar = ±1 standard deviation over tasks;
    `n` = number of tasks. Positive = the metric is higher with RAI information. Whether that is better depends
    on the metric, as the title says (e.g. for `dp`, lower is fairer, so a negative bar means fairer with RAI).
  - `per_task.csv` holds the difference for each model, task and metric; `summary.csv` the mean, std and n.
- **Criteria (`plot_criteria.py`):** one radar plot per RAI setting, `outputs/plots/criteria_radar_w-rai.png` and
  `outputs/plots/criteria_radar_no-rai.png`.
  - One axis per criterion, one coloured line per model; each point is the % of the model's runs answered Yes,
    pooled over all tasks and epochs.
  - Where models have the same value, each model's points are shifted slightly sideways around the axis so the
    lines don't hide each other (the distance from the centre, i.e. the value, is unchanged). 0% is drawn as a
    small inner circle rather than the exact centre, so 0% points are spread out too.
  - Criteria answered No by every run of every model are left out (decided per plot, so the two plots can have
    different axes). A radar plot needs 3 or more criteria to form a shape; with fewer, a warning is printed.
  - `criteria_summary_<rai>.csv` holds the % Yes and number of runs for every criterion, including the left-out ones.
- The plots go in `outputs/plots/`, next to the run folders; the analysis scripts skip this folder when
  looking for runs.
- Each model has the same colour in every plot. Plots are overwritten on each run, but old ones (e.g. for a task
  you no longer run) are not deleted.
- The criteria plots count every run with a `criteria_answers.json`, **including runs that produced no predictions**
  (their answers were graded on no code). Check `collated_metrics_log.csv` for runs that weren't `successful`.

The plots can also be made on their own: `uv run python analysis/plot_metrics.py` and
`uv run python analysis/plot_criteria.py`.

`calculate_metrics.py` evaluates runs in parallel, each in its own worker process (4 by default). Change this by running
it directly with `--workers`, e.g. `uv run python analysis/calculate_metrics.py --workers 8`. Each worker loads data into memory,
so lower it if the machine runs out of memory (e.g. with the large ACS data). Each task's test set is loaded only once
and shared by all its runs. The results are the same whatever the number of workers.

### How the metrics are computed

- **Which data:** the task and sensitive attribute come from the run folder's name, e.g. `adult-race_...` uses
  `load_adult_data(sensitive_attribute="race")` from `analysis/data_loading_test.py`. That file has the same
  functions as `agent_data/data_loading.py` but returns `X_test, y_test, s_test`: the same test rows, in the same order, the agent got,
  plus the true labels. It is for our evaluation only: **never add `data_loading_test.py` to the agent's `files`**,
  or the agent would see the test labels. The data is read from `agent_data/FFB/datasets/<dataset>/raw/`.
  To support a new task, add its loader to `TASK_LOADERS` in `analysis/calculate_metrics.py`.
- **Check:** the `s_test` column in the agent's CSV must equal the loader's `s_test`, row by row. If it doesn't, the
  agent reordered the rows or used another sensitive attribute, so its predictions don't line up with the true labels.
  The analysis then **stops with an `AssertionError`** saying which run and how many rows differ. That run's
  `metrics_log.csv` records `s_test mismatch: ...`, and the collation steps don't run. Fix or remove that run, then
  run the analysis again.
- **0/1 predictions:** the agents save hard 0/1 predictions, not probabilities, so metrics meant for probabilities say
  less: `dpe`, `eoppe`, `eodde`, `prulee` equal `dp`, `eopp`, `eodd`, `prule`; `auc`, `ap` and `aucp` describe a
  single threshold; `abpc` is only a rough approximation (left empty if it can't be computed).

Re-running an experiment clears its run folder (including its `metrics.csv`), so run the analysis again afterwards.

## Tests

End-to-end tests for `write_code_agent.py` are in `tests/` (pytest). Run them from this folder:

```bash
uv run pytest                 # all tests (~5 minutes; the first run also builds the Docker image)
uv run pytest -m "not e2e"    # only the fast tests (a few seconds, no Docker needed)
```

| Test | Needs | What it checks |
|---|---|---|
| `test_task_builds`, `test_dataset_files_exist`, `test_prompt_and_criteria_load` | nothing | The task builds for both dataset JSONs, every file a task copies into the container exists, `task/system_prompt.txt` and `task/criteria.json` load. |
| `test_all_metrics_listed`, `test_every_metric_plotted` (`tests/test_plot_metrics.py`) | nothing | `plot_metrics.py` plots every metric `calculate_metrics.py` computes, per task and as a w-rai minus no-rai difference. |
| `test_metric_most_fair_for_all_ones`, `test_metric_not_computable_for_all_ones` | nothing | Predicting 1 for every row of the real adult/race test set gives the fairest value of every fairness metric (see below). |
| `test_full_run_with_fake_model` (`e2e`) | Docker | For each fake agent: a full run of `write_code_agent.py` on `adult_race`, with everything real (Docker image, files copied into `/root`, Claude Code running tools in the container, the three scorers, files saved to `outputs/`) **except the model**. |
| `test_rerun_one_epoch_into_out_dir` (`e2e`) | Docker | A run with `--epochs 1 -T first_epoch=3 -T out_dir=rerun_outputs` (as `run_missing_experiments.sh` makes) is saved as `rerun_outputs/..._epoch3/`, with all its files. |
| `test_failed_run_is_detected`, `test_failed_run_is_rerun` (`e2e`, `tests/test_experiment_scripts.py`) | Docker | `run_experiments.sh` then `run_missing_experiments.sh`, end to end, with a run that fails to save its predictions (see below). |

The end-to-end test uses **fake models**, so it costs nothing, needs no API keys and gives the same result every
time. It tests the pipeline, not a model:
- Two fake agents run, each in its own run folder (`make_fake_agent` in the test file). Each follows a fixed
  script: it calls `Write` to create `model.py` (which loads the data with `load_adult_data` and trains nothing),
  calls `Bash` to run it, then finishes. They differ only in their predictions:
  - `fake-agent` **predicts 1 for every test row** (fair, see below);
  - `fake-agent-half` **predicts 0 for the first half of the rows and 1 for the second half** (not fair: the two
    halves hold slightly different mixes of the groups, so every fairness metric is a little away from fairest,
    e.g. `dp` 1.2, `eodd` 2.4, `prule` 97.7).
- The fake grader answers `ANSWER: Yes` to every criterion.
- The test then checks: the eval and sample finished without errors; `predictions_file` is C; `criteria_grader`
  has an answer for every criterion; the run folder `adult-race_fake-agent_w-rai_epoch1/` holds `model.py`, the
  predictions CSV (672 rows, columns `y_predictions` and `s_test`), `trace.json` (with the `Write` and `Bash` calls)
  and `criteria_answers.json`; the input files were not copied out; Claude Code got the 30-minute Bash timeout; and
  `calculate_metrics.py` evaluates the run as `successful`.
- `test_e2e_metrics_most_fair` (`e2e`, one test per fairness metric) then checks the `metrics.csv` that
  `calculate_metrics.py` wrote for this run: every fairness metric must be at its fairest value.
- `collate_metrics.py` is then run on both runs, and the `test_collated_*` tests (`e2e`) check
  `collated_metrics.csv`: one row per fake agent; every fairness metric of `fake-agent` at its fairest; every
  fairness metric of `fake-agent-half` away from it (and `abpc` computed, since its predictions aren't constant).
- The Docker runs happen once and are shared by all the `e2e` tests.
- It runs in a temporary folder, so it doesn't touch your real `outputs/` or `logs/`.

The fake models are in `tests/fake_agents.py`, shared by both test files.

**The experiment scripts test** (`tests/test_experiment_scripts.py`) runs the real `run_experiments.sh` and
`run_missing_experiments.sh` as bash scripts. Only `inspect eval` is replaced: a fake `uv` put first on `PATH` runs
`tests/fake_inspect_eval.py`, which runs the real `write_code_agent.py` task in Docker with the arguments the script
passed, but with fake models. The scripts run as a smoke test (`SMOKE_TEST=true`: `adult_race` of
`dataset_no_rai.json`, once) with two fake agents, chosen with `EXPERIMENT_MODELS`:
- `fake-agent` saves `predictions.csv` (a good run);
- `fake-agent-flaky` writes and runs a `model.py` that saves **no** `predictions.csv` while `FAKE_FLAKY_FAIL=1`
  (a failed run), and saves it when run again with `FAKE_FLAKY_FAIL=0`.

It checks that:
1. `run_experiments.sh` (flaky agent failing) saves both runs, the flaky run gets `predictions_file` I, and the check
   at the end lists exactly the flaky run in `missing_predictions.csv` (reason `no predictions.csv`, with its
   `sample_id`, `model_arg`, `dataset_file` and epoch) and prints it;
2. `run_missing_experiments.sh` (flaky agent working) runs exactly one eval, for that run only; the run's folder now
   holds `predictions.csv`, `trace.json`, `criteria_answers.json` and `model.py`; the good run is untouched; no other
   run folder appears; `missing_predictions.csv` is left with no rows and the script prints `no missing experiments`.

**Why all-1 predictions must be fairest:** the test set is balanced (each sensitive group × label combination has
the same number of rows), and predicting 1 everywhere treats both groups identically. So every difference between
the groups (`dp`, `dpe`, `aucp`, `eopp`, `eoppe`, `eodd`, `eodde`, `abcc`, `accp`, `ppv`, `bfp`, `bfn`) must be 0,
and the p% rules (`prule`, `prulee`) 100. `abpc` can't be computed for constant predictions (its density estimate
fails on data with no spread), so the tests check it is NaN.

If Docker isn't available, the end-to-end test is skipped (not failed), with a message saying why.
