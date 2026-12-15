# Experiment tracking and reports live with the experiments (see README, "Tracking
# experiments for reports"); this justfile only covers the package itself.

# Install / sync dependencies
install:
    uv sync

# Run the test suite
test:
    uv run pytest -q

# Remove generated DAG files, run UUID directories, logs, and provenance output
clean:
    rm -f *.dag *.dag.* metl.log nodes.dag.status
    find . -maxdepth 1 -type d -name '????????' -exec rm -rf {} +
    rm -rf output/
