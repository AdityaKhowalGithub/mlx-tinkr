# Security and reporting

Run the demo with synthetic inputs first. Use trusted source code and trusted local model files. Keep simulator snapshots, prompts, embeddings, logs, training examples, SQLite caches and checkpoints outside this checkout. Generated data can reveal private observations or training inputs even when it contains no credentials.

Before sharing a reproduction, replace real data with a minimal generated fixture. Include Python and OS versions, the command and a redacted traceback. For a sensitive issue, use GitHub private vulnerability reporting if enabled. Otherwise open an issue asking for a private contact channel without including sensitive details.

Prompts, completions and rollout tensors are excluded from the default representation of Datum, prepared batches and Rollout. Explicit serialization still contains data. Treat generation output, label strings, CLI manifests, local paths and feature caches as private.
