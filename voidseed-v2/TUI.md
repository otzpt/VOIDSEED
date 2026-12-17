# VOIDSEED terminal

> Written by Claude from a conversation with otzpt, 2026-12-15. `power.c` was also written by Claude, on request.
> The rest is for otzpt to write.

A screen that shows a training run, inspired by the in-game terminal of a game about building your own AI,
but with real numbers.

## What it shows

The numbers here are made up.

```
 VOIDSEED v2   TRAINING                      72.6%
 --------------------------------------------------
 LOSS 2.41   was 2.58
 TALK       ############........   61.0   +2.9
 SECURITY   ###########.........   54.5   +1.2
 CODE       ######..............   31.8   -0.7
 LISTENING  ########............   42.0   +5.8
 --------------------------------------------------
 TEST IN 0:42:10      NEXT RIVAL  GPT-2 small
 --------------------------------------------------
 COMPUTE            POWER                   38%
 2.8 / 11.2 TF      285 / 750 W
 GPU     ############...   200 W
 CPU     ####...........    55 W
 OTHER   ##.............    30 W  (estimate)
 TOTAL   1.84 kWh
```

## How it works

Two separate programs, so closing the screen never stops the training:

1. The trainer adds a line to a log file: step, loss, speed, scores.
2. The terminal only reads that file and draws it, once per second.

The log of the last fine-tuning already works as test data (`100 train 2.1175`, `471 epoch 1 val 1.6026`).

## Where the numbers come from

| Number | Source |
|---|---|
| Loss, progress | the training log |
| Skill scores | the same small test for each skill, run on every checkpoint |
| Rival | GPT-2 small, about the same size, taking the same tests |
| TF | `6 * parameters * tokens per second / 1e12`, without the input token table. An estimate: no sensor gives it |
| TF limit | 11.2 for an RTX 2080 SUPER in 32-bit |
| GPU power | NVIDIA's library (NVML) |
| CPU power | `power.c`, from the energy counter in `/sys/class/powercap` |
| Other | a fixed guess, shown as an estimate |

Skills to test: talk (short chats, scored by hand), security (the 300 questions already used, F1 0.545 today),
code (explain small snippets), listening (does it ask, or lecture?).
The test questions must never be in the training data.

## power.c

```
gcc -O2 -Wall -Wextra -o power power.c
sudo chmod o+r /sys/class/powercap/intel-rapl:0/energy_uj
./power
```

Prints the CPU's watts and the total kWh since it started. The permission is lost on reboot.
The counter is locked by default because very precise power readings can leak secrets to other programs on the same PC.
It goes back to 0 about every 10 to 20 minutes on a Ryzen 5 7600X, and `energy_used` handles that.

## Steps

- [x] CPU power
- [ ] `log.c`: read the log and print each step with its loss
- [ ] One function that draws a bar from 0 to 100
- [ ] Redraw every second
- [ ] GPU power and the TF meter
- [ ] Skill scores, once the tests exist

Later, maybe: the same screen as a very simple page for an old phone on the desk.
