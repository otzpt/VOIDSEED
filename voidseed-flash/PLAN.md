# VOIDSEED flash: plan

> Planning notes written by Claude from a conversation with otzpt, 2026-12-17.
> Nothing here is built yet. Numbers marked "calculated" were not measured.

## Goal

The small one: VOIDSEED on a Raspberry Pi 3 and on a PineTime watch.
The big model for the PC is [voidseed-v2](../voidseed-v2/PLAN.md).

## Devices

| | Raspberry Pi 3 | [PineTime](https://pine64.org/documentation/PineTime/Further_information/Specifications) |
|---|---|---|
| RAM | 1 GB | 64 KB |
| Storage | SD card | 512 KB, plus 4 MB external flash |
| CPU | 4 cores | 1 core, 64 MHz |
| First model | v1, 155 MB at 8 bits | a new, much smaller one |

Calculated for the watch:

- 4 MB holds about 20M parameters at 1.6 bits each, if nothing else uses that flash.
- Assuming the flash reads about 1 MB/s, 1M active parameters at 1.6 bits take about 0.2 s per token.
- The tightest limit is RAM: context, activations and the watch system share 64 KB.

## Engine

- The same `.c` files as v2, built for all three. Plain C, no `malloc`.
- Big arrays are global or `static`, because the stack is small.
- On the PC and the Pi, map the weights file with `mmap`.
- On the watch, read a piece of the weights into a fixed buffer, use it, then read the next one.
- The watch app is C++ (InfiniTime) and includes the C header inside `extern "C"`.

## Watch model

Ideas, in the order to try them. Compare models of the same size in KB and keep a step only if it wins.

1. A normal dense model at 8 bits, with a small vocabulary and a short context.
2. 1.58-bit weights, trained that way from the start, with wider layers.
   [BitNet b1.58 Reloaded](https://arxiv.org/abs/2407.09527) tested models from 100K to 48M parameters and doubled the layer size.
3. A lookup table kept in slow memory. [esp32-ai](https://github.com/slvDev/esp32-ai) runs 28.9M parameters on an
   ESP32-S3 with 25M of them in flash, and reads about 450 bytes of that table per token.
4. Mixture of experts. Only the chosen experts are read from flash, which suits slow storage.
   The risk is that tiny experts all learn the same thing.

## Watch and Pi together

One model is not split between them, because every token would wait for Bluetooth.

- Pi nearby: the watch sends the question, the Pi answers with its bigger model and sends the text back.
- No Pi: the watch runs its own small model.

## Steps

These need the C engine from v2 generating text on the PC first.

- [ ] The same code on the Pi 3 with the v1 weights, with tokens per second measured
- [ ] 8-bit weights
- [ ] Train the dense watch model and run it on the PC
- [ ] Run it on the watch
- [ ] 1.58 bits, then the lookup table, then MoE
