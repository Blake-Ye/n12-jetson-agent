# GGUF weights / GGUF 权重

[scripts/start_server.sh](../scripts/start_server.sh) loads `models/qwen3-1.7b/Qwen3-1.7B-Q4_K_M.gguf` by default. `MODEL_PATH` overrides the file and `ALIAS` sets the server name. The client’s `--model` option selects an alias; it does not load weights.

[独立启动脚本](../scripts/start_server.sh)默认加载 `models/qwen3-1.7b/Qwen3-1.7B-Q4_K_M.gguf`。`MODEL_PATH` 指定权重文件，`ALIAS` 设置服务名称。客户端的 `--model` 只指定请求别名。

The parent deployment has its own `~/projects/N12/models/` directory. `./chat list` reports installed and missing presets. GGUF files are excluded from Git.

主项目在板端使用独立的 `~/projects/N12/models/` 目录。`./chat list` 列出预设及安装状态。Git 不跟踪 GGUF 文件。
