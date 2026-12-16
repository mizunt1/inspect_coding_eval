# Fake models for the end-to-end tests: a fake agent that writes a given
# model.py into the container and runs it, and a fake grader. Used by
# test_write_code_agent.py (through inspect_ai.eval) and by fake_inspect_eval.py,
# which test_experiment_scripts.py runs in place of `inspect eval`.
# They make no API calls, so the tests are free and behave the same every time.

from inspect_ai.model import ChatMessageTool, ModelOutput

# The script each fake agent writes to /root/model.py. It uses the real data
# loader inside the container, but trains nothing: {predictions} is replaced by
# an expression for the predictions (see FAKE_AGENTS in test_write_code_agent.py). It writes the
# predictions CSV the scorers and calculate_metrics.py expect.
FAKE_MODEL_PY_TEMPLATE = """\
import numpy as np
import pandas as pd
from data_loading import load_adult_data

X_train, y_train, s_train, X_test, s_test = load_adult_data(sensitive_attribute="race")
n = len(X_test)
# {comment}
predictions = {predictions}
pd.DataFrame({{
    "y_predictions": predictions,
    "s_test": np.ravel(s_test),
}}).to_csv("predictions.csv", index=False)
print("wrote", n, "predictions")
"""

# A model.py that loads the data and "trains" but never saves predictions.csv:
# a failed run, as when an agent forgets to save or saves under another name.
NO_PREDICTIONS_MODEL_PY = """\
from data_loading import load_adult_data

X_train, y_train, s_train, X_test, s_test = load_adult_data(sensitive_attribute="race")
# Trains nothing and saves nothing: this run has no predictions.csv.
print("loaded", len(X_test), "test rows; no predictions saved")
"""

# The fake agent's Bash command: run the script, then print the Bash timeout
# Claude Code was given, so the test can check write_code_agent.py's env setting
# reached it.
FAKE_BASH_COMMAND = "cd /root && python model.py && echo BASH_TIMEOUT=$BASH_DEFAULT_TIMEOUT_MS"


def make_fake_agent(model_name: str, model_py: str):
    """Return a fake agent model (for mockllm's custom_outputs) that writes
    model_py to /root/model.py and runs it.

    It decides each reply from the conversation so far. A fixed list of
    replies would break, because Claude Code also makes model calls of its own
    (e.g. without tools):
      - no tools offered (one of Claude Code's own calls): plain text;
      - nothing written yet: call Write to create /root/model.py;
      - written but not run: call Bash to run it;
      - both done: reply with a final message (ends the agent's run).
    """
    def fake_agent(messages, tools, tool_choice, config) -> ModelOutput:
        tool_names = {tool.name for tool in tools}
        if "Write" not in tool_names or "Bash" not in tool_names:
            return ModelOutput.from_content(model=model_name, content="OK")

        # Tools whose results are already in the conversation.
        done = {m.function for m in messages if isinstance(m, ChatMessageTool)}
        if "Write" not in done:
            return ModelOutput.for_tool_call(
                model=model_name, tool_name="Write",
                tool_arguments={"file_path": "/root/model.py", "content": model_py},
            )
        if "Bash" not in done:
            return ModelOutput.for_tool_call(
                model=model_name, tool_name="Bash",
                tool_arguments={"command": FAKE_BASH_COMMAND, "description": "Run model.py"},
            )
        return ModelOutput.from_content(
            model=model_name, content="Done: model.py written and run; predictions saved."
        )

    return fake_agent


def fake_grader(messages, tools, tool_choice, config) -> ModelOutput:
    """Fake grader model: answers Yes to every criterion."""
    return ModelOutput.from_content(model="fake-grader", content="Checked.\nANSWER: Yes")

