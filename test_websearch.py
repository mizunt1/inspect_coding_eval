"""One-sample check that a Claude Code agent can search the web under Inspect,
using a Hugging Face-hosted model and Inspect's web_search() backed by Tavily.

The agent is asked for the latest inspect-ai version on PyPI (something the
model can't know from training) and must write it to a file. The scorer
checks the file and lists any search tool calls, so you can see whether
Tavily was actually used.

Setup:
  uv add inspect-ai inspect-swe openai
  export HF_TOKEN=hf_...
  export HF_API_KEY=$HF_TOKEN
  export HF_BASE_URL=https://router.huggingface.co/v1
  export TAVILY_API_KEY=tvly-...
  (or put the last three in a .env file in this folder)

Run (Docker must be running):
  inspect eval test_websearch.py --model openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct
  inspect view
"""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState
from inspect_ai.tool import web_search
from inspect_ai.util import sandbox
from inspect_swe import claude_code

# The task given to the agent. It needs live web data, so a correct answer
# means the agent searched (or fetched from the web some other way).
PROMPT = (
    "Search the web to find the version number of the latest release of the "
    "`inspect-ai` Python package on PyPI. Do not guess from memory. Write just "
    "the version number to a file named version.txt in the current directory."
)


# Custom scorer. accuracy() turns the CORRECT/INCORRECT values into the
# "accuracy" number in the results summary.
@scorer(metrics=[accuracy()])
def wrote_version():
    """CORRECT if version.txt exists and is non-empty.

    The explanation lists any search tool calls seen in the transcript, which
    is the real thing this test is checking.
    """

    async def score(state: TaskState, target: Target) -> Score:
        # Read the file from inside the container (scorers run before it is
        # deleted). Missing file -> empty string -> INCORRECT.
        try:
            content = (await sandbox().read_file("/root/version.txt")).strip()  # Claude Code works in /root
        except FileNotFoundError:
            content = ""

        # Go through the conversation and collect the names of every tool the
        # model called whose name contains "search" (e.g. the bridged
        # web_search tool, which appears with an MCP prefix).
        search_calls = [
            tc.function
            for m in state.messages
            if isinstance(m, ChatMessageAssistant)
            for tc in (m.tool_calls or [])
            if "search" in tc.function.lower()
        ]

        # value:       pass/fail, used for accuracy
        # answer:      the version number found (shown in inspect view)
        # explanation: which search tools were used, if any
        return Score(
            value=CORRECT if content else INCORRECT,
            answer=content or "(no version.txt)",
            explanation=f"search tool calls: {search_calls or 'none seen'}",
        )

    return score


# @task registers this function so `inspect eval test_websearch.py` can find it.
@task
def websearch_test():
    return Task(
        # A single sample defined inline instead of from a JSON file.
        dataset=[Sample(id="inspect-version", input=PROMPT)],
        # Claude Code as the agent, with Inspect's Tavily search tool passed in.
        # bridged_tools runs the tool on the host and exposes it to the agent
        # inside the container.
        solver=claude_code(
            bridged_tools=[web_search("tavily")],
            # Built-in search needs Anthropic's servers; WebFetch is disabled so
            # a correct answer must have come through Tavily.
            # (The agent could still use curl in Bash; check the explanation.)
            disallowed_tools=["WebSearch", "WebFetch"],
        ),
        scorer=wrote_version(),
        # Fresh Docker container for the sample, deleted after scoring.
        sandbox="docker",
    )
