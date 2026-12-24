# llama.cpp runtime / 推理服务

The standalone [launcher](../scripts/start_server.sh) resolves the executable and [weights](../models/README.md) relative to this repository. Run it from the submodule root.

[独立启动脚本](../scripts/start_server.sh)以本仓库为基准定位可执行文件和[模型权重](../models/README.md)。在子模块根目录运行：

```bash
./scripts/start_server.sh
```

| Setting / 配置 | Default / 默认值 |
|---|---|
| `LLAMA_SERVER` | `runtime/llama-cuda-b12782/llama-b12782/llama-server` |
| `PORT` | `8080` |
| `CTX` | `4096` |
| KV cache / 缓存 | `q8_0` |

The parent project uses `orin/serve.sh` on the board with F16 KV cache, port 18080 for chat and 18081 for isolated experiments. Runtime binaries are excluded from Git.

主项目在板端使用 `orin/serve.sh` 和 F16 KV 缓存。日常服务端口为 18080，独立实验端口为 18081。Git 不跟踪二进制文件。
