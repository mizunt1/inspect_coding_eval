# Image for the coding agent's sandbox. Inspect finds this file automatically
# because it sits next to write_code_agent.py, and builds it on the first run
# (later runs reuse the built image).
#
# The sandbox has no internet access (Inspect sets network_mode: none), so
# every package the agent or data_loading.py needs must be installed here.

# Same base image Inspect uses by default; it already includes curl, which
# bridged tools (the Tavily web_search) need.
FROM python:3.12-bookworm

# Packages imported by data_loading.py (numpy, pandas, scikit-learn, folktables, torch,
# torchvision). torch/torchvision come from the CPU-only index, which is much
# smaller than the default CUDA build; the sandbox has no GPU anyway.
# --no-cache-dir keeps pip's download cache out of the image.
RUN pip install --no-cache-dir numpy pandas scikit-learn folktables \
 && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
