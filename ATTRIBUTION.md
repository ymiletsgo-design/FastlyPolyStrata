# Лицензии и авторство (FastlyPolyStrata v5)

Этот репозиторий является форком **[simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)** (лицензия **[MIT](LICENSE)**) и объединяет собственные оптимизации **FastlyLocalAI v5** (`Fastly Resource Governor`, нативный профиль сборки `RTX 4060 Ti sm_89 / CUDA 13.4`, интеграции с `SSD KV`, `DFlash2`, `Looped-Qwen4 v4` и `NVIDIA NOCA`).

- **PolyStrata / Strata** (`MIT License`) — Copyright (c) 2026 Niko1221, VecSzn и контрибьюторы Strata / PolyStrata. Полный текст лицензии сохранён в [LICENSE](LICENSE).
- **RustingStrata** (`RustingStrata License 1.0`) — *Uses RustingStrata by Vasyl Trefilov.* Идеи и архитектура `Resource Governor`, `MFlashKV 16:9` и `PACK21` пришли из ветки [ymiletsgo-design/RustingStrata-MFlashKV-1M-Looped](https://github.com/ymiletsgo-design/RustingStrata-MFlashKV-1M-Looped).
- **Agent-Venus-35BA3B-Heretic-max** (`Apache-2.0`) — веса в репозиторий не включаются.
- **RadixArk/Qwen4-35B-A3B-Dflash2** (`Apache-2.0`) — черновик спекулятивного декодирования, веса в репозиторий не включаются.
- **Looped-Qwen4-35B-A3B** (`MIT`) — адаптер рекурсивных проходов `sliderforthewin/Looped-Qwen4-35B-A3B`, веса в репозиторий не включаются.
- **NVIDIA NOCA** (`Apache-2.0`) — пример конфигурации для управления ПК, браузером и терминалом в изолированной среде WSL2.
- **MiniMax-AI/MFlashKV**, **llama.cpp**, **turboquant**, **FLACT**, **SlenderEngine** (`MIT`) — архитектурные ориентиры и сравнения.

Изменения, внесённые в форк `FastlyPolyStrata v5`:
1. `engine/src/poly/main.cpp`: встроенный `Fastly Resource Governor` (`FASTLY_GOVERNOR=auto|balanced|performance|eco|max`, приоритет `BelowNormal` и защитный порог свободной ОЗУ Windows).
2. `engine/cmake/strata_poly.cmake`: флаг `/Zc:preprocessor` для совместимости `qwen4_gdn_mid_chain.cu` с `CUDA 13.4` (`CCCL`) на `MSVC`.
3. `launchers/start_fastly_v5_venus.ps1`, `integrations/noca/noca_agent_wsl2.toml`, `tools/fastly_v5/*`, `docs/benchmarks/*`: запуск одной командой, сменный `NVMe SSD KV`-кэш, эластичное GPU-зрение, `DFlash2`, `Looped-Qwen4 v4`, `Adaptive Recursive Thinking v2` и воспроизводимые бенчмарки.
