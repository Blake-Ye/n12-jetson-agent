# llama.cpp runtime

The standalone [launcher](../scripts/start_server.sh) resolves the executable and [weights](../models/README.md) relative to this repository. Run it from the submodule root.

```bash
./scripts/start_server.sh
```

| Setting | Default |
|---|---|
| `LLAMA_SERVER` | `runtime/llama-cuda-b12782/llama-b12782/llama-server` |
| `PORT` | `8080` |
| `CTX` | `4096` |
| KV cache | `q8_0` |

The parent project uses `orin/serve.sh` on the board with F16 KV cache, port 18080 for chat and 18081 for isolated experiments. Runtime binaries are excluded from Git.
