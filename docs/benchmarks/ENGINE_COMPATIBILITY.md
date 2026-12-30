# ENGINE_COMPATIBILITY — Матрица совместимости движков для `Agent-Venus-35BA3B-Heretic-max`

**Дата обновления:** 30 декабря 2026 г.  
**Стенд:** `RTX 4060 Ti 8 ГБ` (`sm_89`), `Ryzen 5 7500F 6C/12T` (`Zen 4 AVX-512`), `31,62 ГиБ DDR5`, `NVMe QLC`, `Windows 11 Pro` + `WSL2 Ubuntu`.  
**Целевая модель:** `T1BS/Agent-Venus-35BA3B-Heretic-max-GGUF` (`Apache-2.0`, `33,07 ГиБ` суммарно: **`13,12 ГиБ` таблица энграмм `PLE`** + **`18,16 ГиБ` эксперты MoE (`10 240`, без `blk.40` MTP)** + **`1,78 ГиБ` плотные веса/эмбеддинг**, плюс `mmproj-f16` `0,84 ГиБ`).

> Разделены **самостоятельные движки** (своё ядро и планировщик) и **оболочки** над уже учтённым backend (`llama.cpp` / `ExLlamaV3`).

---

## 1. Самостоятельные движки — проверенный статус

| Движок | Версия / коммит | Лицензия | `Agent-Venus` `Q4_K_M` | Работа с энграммами (`13,12 ГиБ` `PLE`) | CUDA / Windows | Зрение (`mmproj-f16`) | Tool calling | Спекуляция | SSD KV-кэш | Итоговый статус **[Свежие замеры]** |
|---|---|---|---|---|---|---|---|---|---|---|
| **`PolyStrata`** (`simplexai-labs`) | `v0.2.20-poly.18` (`42318d48` / ядро `0.1.66`) | **MIT** | **Да** | **Да (`--ple-direct`, вне кэша Windows!)** | Да / Win CUDA 13.0 | **Да** (`strata-vision.exe`, **`492 мс`** на `1920×1080`) | Да (OpenAI через обёртку) | Окно 8 + lookup (без `blk.40`) | `--pin-dir`, `--shared-prefix-dir`, `--conversation-cache-dir` | **ЛИДЕР СКОРОСТИ И ОЗУ** (`47,19/58,46 ток/с`, `34,9 Вт`, `1 385,5 ток/с` префилл!) |
| **`FastlyLocalAI`** (наш) | **`v4.7-speed`** (`2b70a4c`) | RustingStrata 1.0 + MIT | **Да** | Свой кэш строк (`256 МиБ`, `Prefetch`) | Да / Win CUDA 13.4 | **Да** (встроен в HTTP-сервер, `9,7–10 с` полный `TTFT`) | **Да** (OpenAI/Anthropic) | `MTP-3 + Suffix` (с `blk.40`); `Suffix` без `blk.40` | **Да (`MFlashKV PACK21`, `320 МиБ / 64K`, `5,0 ГиБ / 1M`)** | **ЛИДЕР «ПОД КЛЮЧ» И `Heretic-v3` с MTP** (`37,07/42,57` на `Venus`, `69,48/79,77` на `Heretic-v3`) |
| **`RustingStrata`** | `v1.9.1` (`ac53d84a`) | RustingStrata 1.0 | Частично | `mmap` без защиты ОЗУ | Да / Win CUDA | Да (`89,57 с` `TTFT` на `1920×1080`) | Да | `MTP` (с `blk.40`) | Нет | На `Venus Q4_K_M` **снят `RamWatchdog(1,2 ГиБ)`**; на `Heretic-v3` `62,81 ток/с` |
| **`llama.cpp`** | `b13810` (`2bbde6cd1`) | **MIT** | Частично | `mmap` затягивает `PLE` в ОЗУ | Да / Win CUDA 12.4 | Да (`mtmd`) | Да | Экспериментально | Нет (только файл промпта) | На `Venus Q4_K_M` и `Heretic-v3` **снят `RamWatchdog(1,2 ГиБ)`** (`22,64–23,89 ток/с` до обрыва) |
| **`SlenderEngine`** (`rafid-dev`) | `0.1.57` (`8beb8f65`) | **MIT** | **Нет** (`iq_pack.py` падает!) | Свой `io=direct` | Да / Win MSVC+CUDA `sm_89` | Архитектурно да (`pinned-RAM mmproj`) | Да | `MTP / DFlash2 / DSpark` | Да (`--ssd` pack) | На `Venus`: **`iq_pack.py RC=1: expert tensor is not [*, *, 256] of whole blocks`**. На `Heretic-v3`: **`17,56–19,20 ток/с`** |
| **`FLACT`** (`fashffffffff`) | `v0.1.0` (`9ca8756e`) | **MIT** | Нет (свой `.fqbb/.fqe` для `IQ4_XS`) | Direct | **Linux** (`CUDA 13`, `glibc 2.44+`; в нашем `WSL2` — `glibc 2.43`) | Нет (текст-only) | Да | Батчевый `MTP` + `WY` откат | Только в `3tier` (`GLM-5.3`) | Проведён аудит исходников (`qwen4_moe_fast.cu`, `cpu_cold.rs`), лучшие идеи забраны в план `v5` |
| **`Strata`** (`Niko1221`) | `v0.2.46` (`60ae5d10`) | **MIT** | Да | Частично | Win (установщик) | Да | Да | `MTP / DFlash2` | Ограниченно | Не дублируем: ветка развивается в `PolyStrata` и `RustingStrata` |
| **`MoE-Turbo`** (`appergb`) | `v1.2.0-turbo` | **НЕТ ЛИЦЕНЗИИ** | Заявлено | Неизвестно | Закрытый `Setup.exe` | Не подтверждено | Заявлено | Заявлено | Заявлено | **ИСКЛЮЧЁН** по безопасности и отсутствию `LICENSE` |
| **`ik_llama.cpp`** | `main` | **MIT** | Не проверялся | `mmap` | Требует сборки MSVC+CUDA | Ограниченно | Да | Ограниченно | Нет | Нецелесообразно после провала `llama.cpp b13810` по ОЗУ |
| **`ExLlamaV3` / `ExLlamaV2`** | `v1.7.6` / архив | **MIT** | **Нет** (нет GGUF) | Нет | Win | Частично | Через `TabbyAPI` | Draft model | Нет | **НЕСОВМЕСТИМЫ** (`EXL3/EXL2` only, нет CPU-offload экспертов под `8 ГБ`) |
| **`KTransformers`** | `v0.7.3` | **Apache-2.0** | Ограничено | Нет | **Linux** (`AMX`/серверный ОЗУ) | Нет | Нет | Нет | Нет | **НЕСОВМЕСТИМ** с Windows `8 ГБ` |
| **`vLLM` / `SGLang` / `TRT-LLM` / `MLC-LLM`** | актуальные | Apache-2.0 | Нет GGUF / нет `8 ГБ` CPU-MoE | Нет | Linux / Docker | Да (кроме `MLC`) | Да | Да | Linux-эксперим. | **НЕСОВМЕСТИМЫ** с `Q4_K_M GGUF` на одном `8 ГБ` ПК |

---

## 2. Оболочки над уже учтёнными backend (не самостоятельные движки)

| Проект | Версия | Базовый backend | Отличие |
|---|---|---|---|
| **`KoboldCpp`** | `v1.127.1` (`AGPL-3.0`) | `llama.cpp` | UI + `--moecpu` + `--overridetensors per_layer_token_embd=CPU` |
| **`Ollama`** | `v0.40.26` (`MIT`) | `llama.cpp` | Менеджер моделей и API поверх того же ядра |
| **`LM Studio Runtime`** | Актуальный билд | `llama.cpp` | Проприетарный GUI и автоподбор `ngl` |
| **`TabbyAPI`** | `main` (`AGPL-3.0`) | `ExLlamaV2/V3` | OpenAI-сервер; с `GGUF` несовместим |

---

## 3. Ограничения самой сборки `T1BS/Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf`

1. **Нет встроенной головы `blk.40` MTP** — любые движки с жёстким `--mtp 1..3` требуют либо `--mtp 0`, либо внешней головы `--mtp-model`.
2. **`39,7%` файла (`13,12 ГиБ`) — таблица энграмм `PLE`.** На `31,62 ГиБ` ОЗУ стабильно живут только движки с `Direct I/O` чтением энграмм (`PolyStrata --ple-direct`) или жёстким `Resource Governor` (`FastlyLocalAI v4.7-speed`).
