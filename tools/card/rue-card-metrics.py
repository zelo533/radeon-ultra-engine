#!/usr/bin/env python3
"""rue-card-metrics.py: the card firmware's own readings, once a second, as text. No root needed.

    tools/card/rue-card-metrics.py            one line now (the card must be awake)
    tools/card/rue-card-metrics.py FILE       append a line a second to FILE while the card is awake, until stopped

It reads the amdgpu driver's gpu_metrics file (format 1.3, what SMU 13 cards such as the RX 7900 XT report):
temperatures (edge, hot spot, memory, the three regulators), activity, power, memory and core clock, the
voltages the firmware reports (core, SoC, and one memory-side rail), fan speed and the throttle flags.
It never wakes a sleeping card: a line is only read while runtime_status says active. Reading keeps an awake
card awake, so after three idle readings in a row it waits 20 seconds before the next one, which is longer than
the card's sleep timer: an idle card goes to sleep under this script.
docs/CARD-TUNING.md says what the readings were on our card.
"""
import glob, struct, sys, time


def card():
    best, top = None, 0
    for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
        try:
            if open(d + "/vendor").read().strip() != "0x1002":
                continue
            v = int(open(d + "/mem_info_vram_total").read())
        except (OSError, ValueError):
            continue
        if v > top:
            best, top = d, v
    return best


def line(dev):
    d = open(dev + "/gpu_metrics", "rb").read()
    if len(d) < 120 or d[2] != 1 or d[3] != 3:
        return "gpu_metrics format %d.%d, %d bytes: not the 1.3 layout this script knows" % (d[2], d[3], len(d))
    t = struct.unpack_from("<6H", d, 4)        # edge, hot spot, memory, regulator gfx, soc, mem
    act = struct.unpack_from("<3H", d, 16)     # gfx, memory controller, media
    watts = struct.unpack_from("<H", d, 22)[0]
    avg = struct.unpack_from("<3H", d, 40)     # average gfxclk, socclk, uclk
    cur = struct.unpack_from("<3H", d, 54)     # current gfxclk, socclk, uclk
    thr = struct.unpack_from("<I", d, 68)[0]
    fan = struct.unpack_from("<H", d, 72)[0]
    v = struct.unpack_from("<3H", d, 104)      # soc, gfx, memory-side rail, mV
    ind = struct.unpack_from("<Q", d, 112)[0]
    return ("%d|T edge=%d hot=%d mem=%d vrgfx=%d vrsoc=%d vrmem=%d|act gfx=%d umc=%d|W=%d|uclk avg=%d cur=%d|"
            "gfxclk avg=%d cur=%d|V soc=%d gfx=%d mem=%d|fan=%d|thr=%x ind=%x" % (
                time.time(), *t, act[0], act[1], watts, avg[2], cur[2], avg[0], cur[0], *v, fan, thr, ind))


def main():
    dev = card()
    if not dev:
        sys.exit("no amdgpu card found")
    if len(sys.argv) < 2:
        print(line(dev))
        return
    out = open(sys.argv[1], "a", buffering=1)
    idle = 0
    while True:
        try:
            if open(dev + "/power/runtime_status").read().strip() == "active":
                text = line(dev)
                out.write(text + "\n")
                idle = idle + 1 if "|act gfx=0 umc=0|" in text else 0
            else:
                idle = 0
        except OSError as e:
            out.write("%d|err %s\n" % (time.time(), e))
        time.sleep(20 if idle >= 3 else 1)


if __name__ == "__main__":
    main()
