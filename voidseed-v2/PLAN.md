# VOIDSEED v2: plan

> Planning notes written by Claude from conversations with otzpt, 2026-12-15 and 2026-12-17.
> Only `power.c` exists so far. Numbers marked "calculated" were not measured.

## Goal

Run VOIDSEED in C on a Raspberry Pi 3 and on a PineTime watch, and learn how an LLM works by writing the engine by hand.

The new model should hold a short conversation, with some security and coding knowledge and a good way of talking to people.

The training screen has its own page: [TUI.md](TUI.md).

## Where v1 stands

Counted in the checkpoints:

| Model | Total | Token table | Output layer | Everything else |
|---|---|---|---|---|
| Phase 2 (768 wide, 12 blocks) | 155.4M | 38.6M | 38.6M | 78.2M |
| Phase 1, TinyStories (384 wide, 6 blocks) | 48.5M | 19.3M | 19.3M | 9.9M |

The token table and the output layer have the same shape. Sharing one (weight tying, as GPT-2 does) would save
38.6M in the big model. It has to be done from the start of training.

Other limits to fix in the new model:

- The GPT-2 vocabulary has 50,257 tokens. An own tokenizer with about 16,000 would free a lot of space.
- It only sees 256 tokens. A chat needs more, around 1024.
- Attention has no output layer to mix the heads. Copy that in the C port of v1, then fix it in v2.

## Targets

| | Raspberry Pi 3 | [PineTime](https://pine64.org/documentation/PineTime/Further_information/Specifications) |
|---|---|---|
| RAM | 1 GB | 64 KB |
| Storage | SD card | 512 KB, plus 4 MB external flash |
| CPU | 4 cores | 1 core, 64 MHz |
| Model | Phase 2, 155 MB at 8 bits | a new, much smaller model |

Calculated for the watch:

- 4 MB holds about 20M parameters at 1.6 bits each, if nothing else uses that flash.
- Assuming the flash reads about 1 MB/s, 1M active parameters at 1.6 bits take about 0.2 s per token.
- The tightest limit is RAM: context, activations and the watch system share 64 KB.

## Engine

- Plain C, no `malloc`. Big arrays are global or `static`, because the stack is small.
- On the PC and the Pi, map the weights file with `mmap`.
- On the watch, read a piece of the weights into a fixed buffer, use it, then read the next one.
- The same `.c` files build for all three. The watch app is C++ (InfiniTime) and includes the C header inside `extern "C"`.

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

- Pi nearby: the watch sends the question, the Pi runs the 155M model and sends the text back.
- No Pi: the watch runs its own small model.

## Steps

- [ ] Export the Phase 2 weights to a simple file
- [ ] Load them in C and run one block, with the same numbers as PyTorch
- [ ] Generate text in C on the PC
- [ ] Tokenizer in C, where text comes back identical
- [ ] Training in C on the CPU with a tiny model, gradients checked against PyTorch
- [ ] Training on the GPU, same loss as on the CPU
- [ ] The same code on the Pi 3, with tokens per second measured
- [ ] 8-bit weights
- [ ] Train the dense watch model and run it on the PC
- [ ] Run it on the watch
- [ ] 1.58 bits, then the lookup table, then MoE
