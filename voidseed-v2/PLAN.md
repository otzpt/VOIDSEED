# VOIDSEED v2: plan

> Planning notes written by Claude from conversations with otzpt, 2026-12-15 and 2026-12-17.
> Only `power.c` exists so far.

## Goal

The big one: a new VOIDSEED, rewritten in C and trained from scratch on the PC, with its own training terminal.
It should hold a short conversation, know some security and coding, and be good at talking to people.
Writing it by hand is also how otzpt learns how an LLM works.

- The small version for the Raspberry Pi 3 and the PineTime is [voidseed-flash](../voidseed-flash/PLAN.md).
- The training screen is in [TUI.md](TUI.md).

## Where v1 stands

Counted in the checkpoints:

| Model | Total | Token table | Output layer | Everything else |
|---|---|---|---|---|
| Phase 2 (768 wide, 12 blocks) | 155.4M | 38.6M | 38.6M | 78.2M |
| Phase 1, TinyStories (384 wide, 6 blocks) | 48.5M | 19.3M | 19.3M | 9.9M |

## What changes in v2

| | v1 | v2 |
|---|---|---|
| Code | Python, PyTorch | C, then CUDA |
| Vocabulary | GPT-2's, 50,257 tokens | its own, about 16,000 |
| Token table and output layer | two separate tables | one shared (weight tying, as in GPT-2) |
| Context | 256 tokens | about 1024 |
| Attention | no output layer to mix the heads | with one, as in GPT-2 |
| Size | 155.4M | not decided |

## What it should learn

| Skill | Realistic goal | Test |
|---|---|---|
| Talk | simple, short chats, from many clean examples | short chats, scored by hand |
| Security | small to medium, looking facts up with the search | the 300 questions already used, F1 0.545 today |
| Code | explain small snippets in one language | explain small snippets |
| Psychology and communication | listen, ask, stay calm | does it ask, or lecture? |

- It does not diagnose or act as a therapist. For anything serious it points to a real person.
- Run the same tests on every checkpoint. Skills can fight each other: more code training can make the talking worse.
- The test questions must never be in the training data.
- A local model could write practice chats, if its licence allows it.

## Steps

- [ ] Export the v1 weights to a simple file, with the correct output of each layer
- [ ] Load them in C and multiply a matrix by a vector
- [ ] Run one block, with the same numbers as PyTorch
- [ ] Generate text in C on the PC
- [ ] Tokenizer in C, where text comes back identical
- [ ] Training on the CPU with a tiny model, gradients checked against PyTorch
- [ ] Training on the GPU with CUDA, same loss as on the CPU. An AMD card would need it ported to HIP
- [ ] Train v2, then teach it to chat
