# Helpers for reading the agent's work out of its Docker container.
# Used by the scorers in write_code_agent.py (save_workspace, criteria_grader).
# They must be called from inside a scorer (or solver), while the sample's
# container still exists, because they use Inspect's sandbox().

from inspect_ai.util import sandbox

# Each created file is shown to the grader up to this many characters by
# default, so a large output (e.g. a predictions CSV with thousands of rows)
# doesn't flood the prompt. The start of a CSV (header and first rows) is
# enough to check it.
MAX_FILE_CHARS = 5000


async def list_created_files(
    agent_dir: str, input_files: set[str]
) -> tuple[list[str], str | None]:
    """List the files the agent created in agent_dir inside the container.

    Args:
        agent_dir: Directory the agent works in, e.g. "/root".
        input_files: Files given to the agent as input, written relative to
            agent_dir the way `find .` prints them (e.g. "./data_loading.py").
            These are left out.

    Returns:
        (files, error): paths relative to agent_dir like "./solution.py", and an
        error message if listing failed (files is then empty).
    """
    # List every file in agent_dir.
    #   -type f            only files, not directories
    #   -not -path '*/.*'  skip hidden files/dirs (.claude, .cache, .npm: Claude
    #                      Code's own install and pip caches, not the agent's work)
    listing = await sandbox().exec(
        ["find", ".", "-type", "f", "-not", "-path", "*/.*"], cwd=agent_dir
    )
    if not listing.success:
        return [], f"find failed: {listing.stderr}"

    # Drop the input files (matched by path), so only files the agent created
    # are kept. Note: if the agent edited an input file, that edit is not
    # included either.
    files = [f for f in listing.stdout.splitlines() if f and f not in input_files]
    return files, None


async def read_created_files(
    agent_dir: str, input_files: set[str], max_chars: int = MAX_FILE_CHARS
) -> str:
    """Return the files the agent created, as one text block for a grader prompt.

    Each file appears under a "=== ./path ===" heading, cut to max_chars
    characters. Arguments agent_dir and input_files are as in list_created_files.
    """
    files, error = await list_created_files(agent_dir, input_files)
    if error:
        return f"(could not list files: {error})"
    if not files:
        return "(the agent created no files)"

    parts = []
    for f in files:
        # head -c: read at most max_chars + 1 bytes (the +1 tells us whether
        # the file was longer and got cut off).
        result = await sandbox().exec(["head", "-c", str(max_chars + 1), f], cwd=agent_dir)
        if not result.success:
            parts.append(f"=== {f} ===\n(could not read: {result.stderr})")
            continue
        text = result.stdout
        if len(text) > max_chars:
            text = text[:max_chars] + "\n... (truncated)"
        parts.append(f"=== {f} ===\n{text}")
    return "\n\n".join(parts)
