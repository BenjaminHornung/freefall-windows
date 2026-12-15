# Third-Party Notices

`freefall-windows` combines and adapts work from the following upstream open-source projects:

## 1. Freefall (`walidboulanouar/freefall`)
- **Repository:** https://github.com/walidboulanouar/freefall
- **License:** MIT License
- **Copyright:** Copyright (c) 2026 Freefall contributors
- **Components in this repository:** `brain/` (Python brain, planner loop, decision adapters, safety gate, MCP server, WebSocket session server, and Windows port extensions).

## 2. Dexter-1 (`Steelman-Labs/dexter`)
- **Repository:** https://github.com/Steelman-Labs/dexter
- **Model weights:** https://huggingface.co/SteelmanLabs/Dexter-1-0.8B
- **License:** Apache License, Version 2.0 (see `dexter-server/LICENSE`)
- **Components in this repository:** `dexter-server/` (`interfaces/` and `server/`, adapted with BF16/FP16 inference loading, INT8/FP8/INT4 selective weight quantization, cross-step decode/vision/prompt caches, fast JPEG decode, cached action stats, CUDA/ROCm SDPA fallback, prompt canonicalization, and benchmarking).
- **Modification Notice:** Files in `dexter-server/` have been modified relative to upstream `Steelman-Labs/dexter` for lower VRAM consumption, lower latency, weight quantization, Windows/ROCm compatibility, and built-in benchmarking.
