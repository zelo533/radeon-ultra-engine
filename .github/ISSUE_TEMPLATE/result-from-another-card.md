---
name: Result from another card, driver or model file
about: Report what you measured on a machine that is not listed as tested
title: "Result: <card>, <driver>"
labels: result
---

Follow `AGENTS.md` on your machine first (an AI agent can do it for you). Say "untested" for anything you did not run.

**Machine**
- Card (name and PCI id from `lspci -nn`), memory:
- Driver and Mesa version, kernel:
- Host CPU and RAM:
- Output of `build/src/vk/rue-vkinfo` (attach or paste):

**Software**
- `rue version`:
- Compiler:
- Model file name and SHA-256:

**Tests** (`AGENTS.md`, section 5)
- Tiers run:
- Tests that failed or were skipped, with the first error:

**Numbers**
- In-process benchmark line and token hash (`build/src/engine/rue-gpuparity --mode bench --tokens 700 --kv 16384`):
- Text hash of the four `--draft` modes:
- Speeds of `tools/bench/rue_speed.py` (`AGENTS.md`, section 7), with the commands used:
- Memory clock of the card (`pp_dpm_mclk`) and host load during the runs:

Do not loosen a test to make it pass: a failing bit-identity test is a result worth reporting.
