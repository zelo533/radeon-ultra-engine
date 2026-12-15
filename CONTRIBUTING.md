# Contributing

The most useful contribution is a measured result from a card, driver or model file that is not listed as tested, or a faster engine on this card. This repository states what was measured on one Radeon RX 7900 XT with one model file; your numbers show how far that carries.

## Reporting a result from another card

Follow `AGENTS.md` on your machine (an AI agent can do it for you), then open an issue titled "Result: card, driver" with:

1. The card (name, PCI id from `lspci -nn`), its memory, the driver and Mesa version, the kernel, the host CPU and RAM, and the output of `build/src/vk/rue-vkinfo`.
2. The version (`rue version`), the compiler, the model file name and its SHA-256.
3. Which test tiers you ran (`AGENTS.md`, section 5), and which tests failed or were skipped, with the first error.
4. The in-process benchmark line and its token hash (`build/src/engine/rue-gpuparity --mode bench --tokens 700 --kv 16384`), and the text hash of the four `--draft` modes.
5. The speeds of `tools/bench/rue_speed.py` (`AGENTS.md`, section 7) with the commands used, the card's memory clock (`pp_dpm_mclk`) and the host load.

Say "untested" for what you did not run. Do not loosen a test to make it pass: a failing bit-identity test is a result worth reporting.

## Reporting a faster engine or a faster published result

If you have measured Qwen4-35B-A3B faster than the numbers in `README.md` on a Radeon RX 7000 card, with any engine, open an issue with the card, driver, engine and version (a commit id), the model file and its checksum, the prompt, the exact command, and the speed with its unit. We add it to `docs/BENCHMARKS.md` (section 7) and measure it on our card where we can. Results for this exact model file on the same card are the most useful, because they are comparable.

## Pull requests

Keep a change to one subject. Run `ctest -L unit`; for a change that touches kernels or drafting also run the card suites (`AGENTS.md`, section 5) and report the numbers; a change that touches the output must keep the text hashes of `docs/BENCHMARKS.md` section 3.1. If you port code or tables, put the source and its licence in the file header and add a line to `NOTICE.md`. One accepted change is one version (see "Versioning" in `README.md`): the version in `CMakeLists.txt`, an entry in `CHANGELOG.md`, and the measured numbers with their conditions.
`python3 tools/env_table.py --check` and `python3 tools/img/chart_data.py --check` must pass after a change that touches environment variables or the tables of `README.md`.
