# Card tuning: what the card itself still had to give

![Tuned card against stock: plain decode +4.9 %, code +6.8 %, thinking text +5.6 %, reading +9.5 % to +10.9 %](img/card-tuning-gains-light.svg#gh-light-mode-only)
![Tuned card against stock: plain decode +4.9 %, code +6.8 %, thinking text +5.6 %, reading +9.5 % to +10.9 %](img/card-tuning-gains-dark.svg#gh-dark-mode-only)

**Everything in this document was measured with one model, one engine and one card:** the model file
`Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf` from
`Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF` (the uncensored, abliterated 3-bit build named in the
README; 17,335,370,080 bytes, SHA-256 `475ae859344f2880317038245bb924e974ac1ee35817a75deb4a441ec6e75fba`), run by
this engine on a development tree of 2026-12-14 (section 5), on one Radeon RX 7900 XT. The gains above
are what two of the card's own settings added on top of the engine: **+4.9 % plain decode, +6.8 % code,
+5.6 % thinking text and +9.5 % to +10.9 % prompt reading, with every answer identical to the stock card's.** Another
model, engine or card will give other numbers and other limits.

Against Strata 0.1.79, a general engine measured on the same card and model file on 2026-12-12 on the
stock card as it was served (DFlash2 drafter, reading chunk 32,768; decode: mean of two rounds on two starts, reading: best of several starts; `docs/BENCHMARKS.md`
section 5), this engine on the tuned card is at +133 % plain decode (112 to 260.7 tokens per second, the latter from the in-process benchmark), +123 %
code (252 to 563), +111 % thinking text (169 to 357), and +105 % and +71 % reading the two long prompts (2,660
to 5,462 and 3,290 to 5,611, first request each). Most of that is the engine; the card tuning is the last 11 to
18 points. Strata is a general engine for many models and cards; this one is built for one model on one card.
Card tuning would help Strata too; we did not measure that.

![This engine against Strata on the same card and model file: +133 % plain decode, +123 % code, +111 % thinking text, +105 % and +71 % reading](img/vs-strata-light.svg#gh-light-mode-only)
![This engine against Strata on the same card and model file: +133 % plain decode, +123 % code, +111 % thinking text, +105 % and +71 % reading](img/vs-strata-dark.svg#gh-dark-mode-only)

This is the record of one question and the tests that answered it: after the engine was as fast as we could make it,
was the Radeon RX 7900 XT itself holding anything back, and can that be had safely? It is written so that an owner
of a similar card, or an AI agent working for one, can repeat it: the commands, the order, when to stop, and what we
measured on our card. `tools/card/` holds the scripts.

Everything here was measured on one card on one day (2026-12-14). Another card of the same model will stop at
different values. Treat our numbers as what to expect roughly and our procedure as what to do exactly.

> **Read this first.** Raising a memory clock and lowering a voltage are done here through the driver's own,
> documented controls, inside the range the card's firmware allows, and nothing is kept over a reboot. That is
> the safety net: a reboot or a power cycle always brings the stock card back. It can still go wrong:
>
> - **Wrong results without any error.** On our card a memory clock 4 % above the last good step, and a voltage
>   25 mV below the last good step, both produced wrong output while every program ran to its end. A check
>   that compares answers catches this only for the answers it compares.
> - **A crash or a hang.** A job can fail, or the card can stop responding until the machine is power-cycled.
>   Ours never hung in about 80 runs; do not count on that.
> - **Heat.** A card with a poor thermal contact (ours is one) is hottest at its hot spot and on its memory.
>   The scripts stop 10 C under the card's own critical temperatures.
> - **Your card is not our card.** Every limit in this document is where one card stopped on one day.
>
> The one command that undoes everything: `sudo tools/card/rue-card-root reset` (run it while a job is on the
> card), or reboot. Do not make a setting permanent on the strength of our table.

## 1. Short answer

With the card's own controls and nothing else, at the power cap we use (253 W), our card went from the stock
numbers to these, with every answer identical to stock:

| | plain | code, drafting | thinking, drafting | reading 7,810 tokens | reading 37,224 tokens |
|---|---:|---:|---:|---:|---:|
| stock | 248.6 | 527 | 338 | 4,988 / 5,454 | 5,061 |
| memory clock 1,300 MHz and -150 mV | 260.7 | 563 | 357 | 5,462 / 6,050 | 5,611 |
| | +4.9 % | +6.8 % | +5.6 % | +9.5 % / +10.9 % | +10.9 % |

(tokens per second; the two reading figures are the first and the second request for the same prompt.)

- **The memory clock** is what plain decode follows. Our card's memory stops keeping up between 1,370 and
  1,375 MHz (stock 1,250) and returns wrong data at 1,400. We use 1,300.
- **The voltage offset** is what prompt reading follows. Our card was right down to -175 mV and wrong at -200.
  We use -150.
- **The COMPUTE power profile** gave nothing (0.4 % slower).
- There is **no hidden lock** of the NVIDIA kind to lift (section 2), and no memory timing or memory voltage
  control that Linux can reach on this card (section 6).

That setting then ran for 41 minutes in one piece: the bandwidth test, the speed runs, all 40 card suites of
that tree (27 minutes, all passed) and a 10-minute soak without a mismatch; hot spot 84 C at most,
memory 68 C, no kernel message. That is what "held" means in this document. It is not a statement about
months of use.

## 2. Is there a hidden lock, as on the NVIDIA cards?

The question came from reports that some consumer NVIDIA cards run half-precision matrix work at a reduced rate set by
their signed firmware, and that lifting it sped up prompt processing while token generation stayed the same (generation
is bound by memory bandwidth). We did not test any NVIDIA card and did not keep the sources of those reports, so this
document makes no statement about them.

For the Radeon RX 7000 cards we found no report of an equivalent limit, and our own measurements leave no room for
one of that kind on this card:

- **Memory.** The bandwidth test in `spike/bw` reads 791 GB/s at the stock memory clock. The card's 20 GB of GDDR6
  on a 320-bit bus at 20 Gbit/s per pin is 800 GB/s on paper. Token generation is bound by this figure, and at
  stock there is 1 % between what the card delivers and what its memory can do.
- **Matrix instructions.** The engine already uses the card's matrix-multiply instructions
  (`VK_KHR_cooperative_matrix`, 8-bit) where they help. AMD documents their rate; we found no claim and no sign
  that the shipped rate is below the documented one.
- **Firmware.** The RX 7000 firmware is signed and its power tables are not editable with the tools that worked on
  older cards. We did not try to modify firmware and do not suggest it.

What the card does leave unused are three ranges that the Linux driver exposes on purpose:

| control | stock on our card | range the card allows | what it is |
|---|---|---|---|
| top memory clock | 1,250 MHz | up to 1,500 MHz | the GDDR6 clock; bandwidth follows it |
| core voltage offset | 0 mV | down to -450 mV | less voltage = less heat for the same work; under a power cap, more clock |
| power profile | BOOTUP_DEFAULT | 8 named profiles, one is COMPUTE | how the card moves between its clock levels |

Section 5 says what each one gave.

## 3. What you need

- Linux with the `amdgpu` driver, and overdrive switched on at boot: the kernel command line needs
  `amdgpu.ppfeaturemask=` with bit `0x4000` set (ours: `0xfff7ffff`). Without it the clock file has no controls.
  Check: `cat /sys/module/amdgpu/parameters/ppfeaturemask`.
- Root, for the writes only. `tools/card/rue-card-root` is the one script that runs as root; read it first, it is
  short. It accepts a memory clock inside the card's printed range, a voltage offset from 0 to -300 mV, the two
  profile names, and a reset.
- This engine built (`docs/DEV.md`), the model file (`RUE_MODEL`), and the bandwidth test built once:
  `make -C spike/bw` (it needs `glslc` and the Vulkan headers). The bandwidth test picks the card by PCI device id
  `0x744c` (RX 7900 XT and XTX); for another card set `BW_DEVICE_ID=<hex id>`. We ran it on the 7900 XT only.
- The card must be awake for its clock file to exist. A card with no display attached sleeps within seconds of
  its last job, and a write to a sleeping card fails. The scripts keep a load running while they write.
- A way to power-cycle the machine if the card hangs. Ours never did; a voltage that is too low is how it happens.

What the card allows, and what is set now (run it while a job is on the card):

    sudo tools/card/rue-card-root status

The lines under `OD_RANGE` are your card's limits; use them, not ours.

## 4. The procedure

One run = wake the card, write the settings, measure, reset. `tools/card/rue-card-run.sh` does exactly that and
ends with one line that says `OK` or `STOP` and why. The reset is part of every run, also when it fails.

    tools/card/rue-card-run.sh LABEL MODE ["mclk 1300"] ["volt -25"] ["profile compute"]

Modes: `mem` (bandwidth test, then the plain bench three times; about 2 minutes), `speed` (server requests with
drafting, and two long prompts read; about 2 more minutes), `suites` (the engine's card tests, about 45 minutes),
`soak` (the plain bench in a loop for `SOAK` seconds).

**Step 0, stock.** `tools/card/rue-card-run.sh stock mem,speed`. This is your reference: the bandwidth figure, the
speeds, and the answer hashes. The engine's output for a fixed request is the same on every run, so from here on
*any* run whose hashes differ from the stock run's is a failed run, whatever its speed. Run it twice more during
the session; on our card the speeds of two stock runs differ by up to 1 %, the hot spot by 10 C depending on what
ran before.

**Step 1, power profile.** `... compute mem,speed "profile compute"`, alternating with stock runs. Keep it only
if it is faster by more than your stock runs differ.

**Step 2, memory clock.** `tools/card/rue-card-ladder.sh mclk 1275 1300 1325 ...` up to your card's limit, in
steps of 25 MHz. Each step is its own run. The ladder stops at the first step where

- a checksum of the bandwidth test or an answer hash is wrong, or
- the kernel log gained an `amdgpu` error, or
- the hot spot or the memory came within 10 C of the card's own critical temperature, or
- **the bandwidth figure rose by less than half of what the step is worth, or fell.**

The last one is the one that fires first. A memory link that is clocked too fast does not deliver wrong data at
once: it detects the bad transfer and repeats it. Every answer is still right, the plain bench can even still get
faster, and the only sign is that bandwidth stops following the clock. Past that point wrong data is a matter of
temperature and time. So the last clean step is not the setting to use: **use 50 MHz less**, and soak that.

**Step 3, voltage.** `tools/card/rue-card-ladder.sh volt -25 -50 -75 -100`. Each step runs `mem,speed`. It stops
at a wrong hash, a kernel error or a failed run; a hang is also possible. Use 25 mV less offset than the last
clean step. Whether lower voltage makes anything faster depends on what limits your card: under a power cap it
should, at the stock cap with thermal headroom it may only make the card cooler.

**Step 4, together, for longer.** One run with the chosen settings and `mem,speed,suites,soak`: every hash equal
to stock, all card suites passing, the soak without a mismatch. Then leave the card idle for ten minutes, start a
plain run, and look at `status`: the settings are gone after a sleep on our card (section 6).

**What counts as a gain.** Only what is larger than the difference between your own stock runs.

## 5. What we measured

Radeon RX 7900 XT (XFX, PCI 1002:744c, vBIOS 113-31TESHBS1-L01), PCIe 4.0 x16, power cap 253 W (the card's
minimum; default 282 W, see section 6), kernel `amdgpu`, RADV. Engine: a development tree of the same day, before the release gate (it differs from v1.0.0 by a plain-decode kernel change worth about 0.5 %, changes to tests and test hooks, and review fixes; the
stock numbers below are its own, not the ones of the README table). Model: Qwen4-35B-A3B GSQ-RCO IQ3_S. Plain = `rue-gpuparity --mode bench`, 700
tokens; code and thinking = `rue serve --draft auto`, 700 tokens; reading = client-side rate (prompt tokens over the time to the first token) for a 7,810-token and
a 37,224-token prompt, `--draft none`; first request unless stated. Bandwidth = best figure of `bw stream 2.5`.

All speeds are tokens per second. "ok" = every answer hash equal to the stock run's.

**Stock, and how much it moves.** Eleven stock runs over five hours: bandwidth 790.7 to 791.1 GB/s, plain 247.8
to 248.9, code 523 to 529, thinking 335 to 339, reading 4,947 to 5,011 (first request) and 5,396 to 5,468
(second) for the short prompt, 5,003 to 5,069 for the long one. So about 1 % for the speeds, and far less for
the bandwidth figure, which is why the bandwidth figure is the one to judge a memory clock step by.

**Power profile.** COMPUTE against BOOTUP_DEFAULT, two pairs: plain 247.2 to 247.8 against 248.2 to 248.9, code
522 to 525 against 525 to 529, same hashes. Not kept.

**Memory clock, first pass** (voltage stock; the card's fan curve had been cleared by the reset of the run
before, see section 6, so the memory ran at 74 to 76 C):

| MHz | bandwidth GB/s | plain | result |
|---:|---:|---:|---|
| 1,250 | 790.9 | 248.5 | stock |
| 1,275 | 806.6 | 251.4 | ok |
| 1,300 | 822.1 | 254.7 | ok |
| 1,325 | 837.4 | 257.8 | ok |
| 1,350 | 852.5, 852.8 | 260.5 | ok |
| 1,375 | 847.7, 849.3 | 263.0 | answers ok, bandwidth fell: stop |

Each clean step is worth 15.5 to 15.8 GB/s, exactly what 25 MHz of 1,250 is. At 1,375 the 2 GiB read fell to
about 800 GB/s while plain decode still rose.

**Memory clock, cooler memory** (card fan at 100 %, memory 66 to 69 C):

| MHz | 1,350 | 1,355 | 1,360 | 1,365 | 1,370 | 1,375 | 1,380 | 1,390 | 1,400 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bandwidth GB/s | 852.6 | 856.2 | 859.3 | 862.0 | 865.5 | 860.6 to 862.3 | 856.6 | 861.4 | 852.0 |
| answers | ok | ok | ok | ok | ok | ok | ok | ok | **wrong** |

Bandwidth follows the clock to 1,370 MHz. From 1,375 it wanders, its median drops (726 GB/s at 1,400), and at
1,400 two of three plain runs gave a different token sequence. The bandwidth test's own checksums were all
still right at 1,400. With the normal fan curve (memory 70 C) 1,375 gave 859.6.

**Voltage offset** (memory clock stock):

| mV | plain | code | thinking | reading short (2nd) | reading long | result |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 248.5 | 527 | 338 | 5,454 | 5,062 | stock |
| -25 | 249.5 | 531 | 340 | 5,554 | 5,161 | ok |
| -50 | 250.6 | 534 | 342 | 5,665 | 5,246 | ok |
| -75 | 251.9 | 540 | 344 | 5,746 | 5,326 | ok |
| -100 | 252.1 | 545 | 346 | 5,822 | 5,411 | ok, two runs |
| -125 | 252.5 | 541 to 550 | 342 to 348 | 5,931 | 5,501 | ok, two runs |
| -150 | 253.5 | 546 to 553 | 344 to 349 | 6,010 | 5,590 | ok, two runs |
| -175 | 254.8 | 556 | 350 | 6,106 | 5,682 | ok |
| -200 | 255.5 | 559 | 353 | 6,211 | 5,760 | **wrong**: the long prompt's answer |

The card draws its full 253 W in every row. The firmware spends the offset on core clock: the core voltage it
reports under load fell only from 976 to 956 mV at -150.

**Both together** (normal fan curve):

| MHz / mV | plain | code | thinking | reading short (2nd) | reading long | result |
|---|---:|---:|---:|---:|---:|---|
| 1,300 / -125 | 259.7 | 560 | 356 | 5,940 | 5,508 | ok |
| **1,300 / -150** | **260.7** | **563** | **357** | **6,050** | **5,611** | ok |
| 1,300 / -175 | 261.9 | 568 | 359 | 6,138 | 5,698 | ok |
| 1,325 / -150 | 263.8 | 559 | 354 | 6,037 | 5,608 | ok |
| 1,350 / -150 | 267.4 | 573 | 364 | 6,050 | 5,608 | ok |
| 1,375 / -150 | 270.8 | 577 | 368 | 6,048 | 5,607 | ok |
| 1,400 / -150 | | | | | | **wrong**: plain, thinking and the long prompt |

The two controls add up and do not help each other: the clock moves plain, code and thinking, the offset moves
everything a little and reading most, and the lower voltage does not move the memory clock's wall. 1,375 MHz
with -150 mV is the fastest clean short run we saw (plain 270.8, +8.9 %); it sits one step from wrong answers
on the clock and two on the voltage, so it is not what we use.

**The setting we use, in one long run** (1,300 MHz and -150 mV; bandwidth test, speed runs, card suites, soak,
41 minutes): bandwidth 822.1 GB/s; plain 260.1 to 260.7; code 564; thinking 357; reading 5,471 / 6,043 and
5,611; 40 of 40 card suites passed in 1,632 s; soak 24 rounds, none wrong; hot spot 84 C, memory 68 C; no
`amdgpu` message. The stock card in the same hour: 40 of 40 suites, the stock speeds of section 1.

**A raised power cap** (282 W written, with the chosen setting): no effect on power drawn or on any speed;
see section 6.

## 6. Things that turned out to matter

- **Bandwidth stops following the clock before answers go wrong.** This is the early warning, and it is the
  only one. At 1,375 MHz every hash was right and plain decode was faster than at 1,350; only the bandwidth
  figure said no. Within such a run the figure starts high and decays as the memory warms (849 falling to 814
  GB/s while the memory went from 58 to 74 C; at 1,350 it rises over the run, as at stock).
- **Temperature moves that point, not the wall.** A memory at 76 C stopped scaling above 1,350 MHz, at 68 C
  above 1,370. Wrong answers came at 1,400 either way.
- **A checksum of the test is not a check of your answers.** At 1,400 MHz the bandwidth test verified all 584
  of its configurations while the engine's output was wrong. At -200 mV four of five answers were right and
  the fifth, the 37,224-token prompt, was not. Compare the answers of the work you actually run.
- **The clock reset clears the fan curve.** `r` and `c` written to `pp_od_clk_voltage` also dropped our custom
  fan curve and re-enabled fan stop: after one reset the fan stood still at 46 C, and the runs that followed
  had a hot spot 6 to 8 C higher until we noticed. `rue-card-root reset` now reads the curve first and writes
  it back; if you set your curve with another tool, check it after a reset.
- **The card has to be awake.** Its clock file has no controls while it sleeps, and it sleeps seconds after its
  last job (ours after 11 seconds). The settings survive that sleep: set, asleep for 40 seconds, awake again
  with the same memory clock, offset and fan curve. They do not survive a reboot. A program that reads the
  card's files once a second (a monitor, our own metrics script in its first version) keeps an awake card
  awake for as long as it runs.
- **Things that do not exist on this card under Linux**, each checked:
  - *Firmware feature switches* (memory rail scaling, memory clock deep sleep): the file `pp_features` is
    read-only on kernel 7.3 for this card; a write is refused even for root.
  - *Memory timings* ("Fast Timing" in the Windows driver): the kernel's tuning table for this card family has
    no such field and no firmware message for it; the driver's maintainers have answered a request for it with
    "not available on Linux". The card's vBIOS holds one timing set per memory clock range (16 for our Samsung
    memory) and no second, faster set.
  - *Memory voltage*: not in the tuning table. The firmware's own metrics report one memory-side rail, at
    802 mV under load whatever the memory clock, so the firmware adds nothing for a raised clock. Others
    raise the memory supply by commanding the card's voltage regulators over its internal I2C bus; on our
    card, with firmware 78.135.0, a read of the three regulator addresses on that bus failed, so that route
    is closed here. We did not try an older firmware.
  - *A modified vBIOS or power table*: the card runs only signed firmware, and this card has no `pp_table`
    file to upload a changed table to.
- **A soak has to keep the card busy.** A short bench in a loop spends most of its time loading the model. The
  soak mode runs long plain runs back to back (the card was busy 84 % of the time in ours).
- **Raising the power cap did nothing here, and we do not know why.** Twice we ran the chosen setting with the
  cap written as 282 W (the card's default), once before and once after the clock and voltage. The cap read
  back as 282 W, the card drew 254 W on average, and every speed was the same as at 253 W. The firmware's
  throttle flag for the power limit was set during practically every busy second of the day, so a power limit
  is what holds the card; it stayed at 253 W. After each reset the cap read 253 W again by itself. A third, short run (about a minute: the bandwidth test and plain decode only) had 282 W written alone, at the stock clock and voltage: the cap read back as 282 W and the card drew 258 W on average
  under load (292 W at most), 4 W more than at 253 W, at the same speed (plain decode 248.7 to 248.8) and a hot spot of 69 C. That does not settle it: either this load needs no more than about 258 W at stock clocks,
  or something still holds the card near its lowest cap. The drafting and reading loads were not run with 282 W written alone.
- **The power cap decides what the voltage offset is worth.** Ours is at the card's minimum (253 W) because at
  the default (282 W) this card's hot spot reaches 110 C. A card that can run its default cap will see other
  numbers, and probably a different last good offset.

## 7. Not verified

- Any card but this one. The procedure is meant to carry over; the numbers are not.
- Stability beyond what we ran: 41 minutes at the chosen setting including the 40 card suites
  and a 10-minute soak in which the card was busy a little over half the time. No days of use, no warm room, no other workload.
- The default power cap (282 W) or a raised one. Everything here is at 253 W drawn, also the two runs in
  which 282 W was written (section 6).
- Offsets between -175 and -200 mV, and memory clocks between 1,390 and 1,400 MHz.
- The tests added since the tuning runs (the tuned setting ran 40 card suites; the release has 59).
- Whether an older firmware file reopens the regulator bus, and anything about raising the memory supply.
- The reports about NVIDIA cards in section 2 (no source kept, not tested), and what forum posts say
  other owners' cards reach.
- `rue-card-root` itself was not run as root on our card: the same commands ran through a privileged helper of
  the test machine that is not part of this repository, and the script's parsing and refusals were tested against
  a copy of the card's control files. Its fan-curve keep was tested the same way, not on the card.
  `rue-card-run.sh`, `rue-card-sum.sh` and the metrics script ran on the card through that helper;
  `rue-card-ladder.sh` did not.

## 8. Files

| file | what it is |
|---|---|
| `tools/card/rue-card-root` | the root script: status, mclk, volt, profile, reset |
| `tools/card/rue-card-run.sh` | one measured run with settings, reset at the end, one summary line |
| `tools/card/rue-card-sum.sh` | the summary line and verdict of a finished run |
| `tools/card/rue-card-ladder.sh` | the memory clock or voltage steps, with the stop rules |
| `tools/card/rue-card-metrics.py` | the firmware's own readings once a second (temperatures, clocks, reported voltages), no root |
| `spike/bw/` | the bandwidth test (`bw stream`), with its own report |
| `card-tune/` (made by the scripts) | per run: `.out` log, `.card` once-per-second card state, `-stream.log`; `reference` = your stock hashes |
