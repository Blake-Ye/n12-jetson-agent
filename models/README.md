# GGUF weights

[scripts/start_server.sh](../scripts/start_server.sh) loads `models/qwen3-1.7b/Qwen3-1.7B-Q4_K_M.gguf` by default. `MODEL_PATH` overrides the file and `ALIAS` sets the server name. The client’s `--model` option selects an alias; it does not load weights.

The parent deployment has its own `~/projects/N12/models/` directory. `./chat list` reports installed and missing presets. GGUF files are excluded from Git.
