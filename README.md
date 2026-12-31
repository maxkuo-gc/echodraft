# EchoDraft

Make a Qwen3-ASR model write faster by training a small helper for it. The helper, called a draft model, guesses the next few tokens. Qwen3-ASR checks all the guesses in one step and keeps only those it agrees with, so Qwen3-ASR still decides every token. This is speculative decoding.

This repository contains the complete training recipe for draft models of [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) and [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), and of models fine-tuned from them. You need no transcripts: the draft model learns from what Qwen3-ASR itself writes. It is the Qwen counterpart of [whisper-draft](https://github.com/maxkuo-gc/whisper-draft).

[繁體中文](README.zh-TW.md) · [Training guide](docs/training.md) · [Technical report (PDF)](docs/EchoDraft-report.pdf) · [Illustrated write-up](https://huggingface.co/spaces/Maxkuo/echodraft)

For the Taiwanese Mandarin fine-tunes there is a faster successor, [EchoDraft-Full](https://github.com/maxkuo-gc/echodraft-full), which drafts the whole sentence at once.

To transcribe many recordings at once with these draft models, use [EchoDraft-Batch](https://github.com/maxkuo-gc/echodraft-batch).

| Draft models | 0.6B | 1.7B |
|---|---|---|
| For the official Qwen3-ASR | [Qwen3-ASR-0.6B-EchoDraft](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-EchoDraft) | [Qwen3-ASR-1.7B-EchoDraft](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-EchoDraft) |
| For the Taiwanese Mandarin fine-tunes | [Qwen3-ASR-0.6B-zh-TW-EchoDraft](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-EchoDraft) | [Qwen3-ASR-1.7B-zh-TW-EchoDraft](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-EchoDraft) |

[![Qwen3-ASR-1.7B-zh-TW on an RTX 3060 Ti, without and with the draft model](docs/media/rtx3060ti-1.7b-k5.gif)](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)

The demos were recorded with the draft models released on 2026-12-20. Ten minutes of a four-person meeting from AliMeeting, a corpus not used for training, cut into 144 speech segments and replayed in real time: Qwen3-ASR-1.7B-zh-TW took 67.7 s without the draft model and 34.4 s with 5 guesses per round. 139 of the 144 segments gave identical output; in the other 5, a few words differ, because bfloat16 rounding can swap two almost tied tokens and the next words can then follow a different path. The card used 2.53 Wh and 1.26 Wh. These times include the audio encoder; the [video](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4) has the details.

[![Qwen3-ASR-0.6B-zh-TW on an RTX 3060 Ti, without and with the draft model](docs/media/rtx3060ti-0.6b-k5.gif)](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)

The same meeting with Qwen3-ASR-0.6B-zh-TW: 70.0 s without the draft model and 34.9 s with 5 guesses per round, 133 of the 144 segments identical (the others differ by one to four characters), 1.58 Wh and 0.94 Wh ([video](https://huggingface.co/Maxkuo/Qwen3-ASR-0.6B-zh-TW-draft/blob/main/demo-rtx3060ti-k5.mp4)).

## Results

Decoding speedup of the official Qwen3-ASR with its EchoDraft, 5 guesses per round, one segment at a time, 40 segments from each test set, each timed three times. The RTX 3060 Ti runs PyTorch with CUDA Graphs in bfloat16, the Apple M5 runs MLX with Qwen in 8 bits. None of the test sets is in the training data.

| Test set | RTX 3060 Ti, 0.6B | RTX 3060 Ti, 1.7B | Apple M5, 0.6B | Apple M5, 1.7B |
|---|---|---|---|---|
| LibriSpeech test-clean, English, read | 3.13x | 3.11x | 2.34x | 2.53x |
| LibriSpeech test-other, English, read | 2.80x | 2.91x | 2.07x | 2.38x |
| AISHELL-1 test, Mandarin, read | 2.57x | 2.62x | 1.96x | 2.12x |
| AliMeeting, Mandarin meetings | 2.26x | 2.35x | 1.70x | 1.96x |
| AISHELL-4 test, Mandarin meeting | 2.26x | 2.32x | 1.67x | 1.79x |
| AMI, English meetings | 2.18x | 2.32x | 1.59x | 1.91x |
| **Average** | **2.53x** | **2.60x** | **1.89x** | **2.12x** |
| Average including the audio encoder and the prompt | 1.90x | 2.03x | 1.61x | 1.75x |

The [technical report](docs/EchoDraft-report.pdf) compares EchoDraft with EAGLE-3 and with other sources of audio for the draft model, and the model cards have the numbers for 1 to 8 guesses. The Taiwanese Mandarin models have their own numbers on their cards.

The text can differ slightly: reading several tokens at once rounds numbers differently, so two choices that are almost tied can swap. On the RTX 3060 Ti that happened in 23 (0.6B) and 12 (1.7B) of the 240 segments, on the M5 in 3 and 2. The CUDA Graphs loop is our own and not part of this package; `try` uses plain PyTorch and is slower. With several segments decoded together the gain is smaller.

## Try it

```bash
uv venv --python 3.12 && uv pip install --torch-backend=auto "qwen3-asr-draft[vad] @ git+https://github.com/maxkuo-gc/echodraft"
source .venv/bin/activate
hf download Maxkuo/Qwen3-ASR-0.6B-EchoDraft --local-dir qwen-draft
qwen3-asr-draft try audio.wav --model Qwen/Qwen3-ASR-0.6B --draft qwen-draft
```

This decodes the file twice, without and with the draft model, and prints the time, the tokens per round, the number of chunks with identical tokens and the text. The first run downloads Qwen3-ASR-0.6B. The package and its command are called `qwen3-asr-draft`. The released draft models work only with the checkpoint they were trained for. Python 3.11 to 3.13. WAV, FLAC, OGG and MP3 files work.

A file of up to 30 seconds is decoded as one chunk. A longer file is cut into pieces of speech with [Silero VAD](https://github.com/snakers4/silero-vad), which the `vad` extra installs.

## Train one for your Qwen3-ASR model

Put the audio in one subfolder per corpus, for example `audio/meetings/` and `audio/talks/`. Use the kind of recordings you want to speed up. Then:

```bash
MODEL=Qwen/Qwen3-ASR-0.6B                   # or your own fine-tuned Qwen3-ASR
qwen3-asr-draft label    --model $MODEL --audio audio --out labels
qwen3-asr-draft features --model $MODEL --labels labels --out features
qwen3-asr-draft train    --model $MODEL --features features --out my-draft
qwen3-asr-draft evaluate --model $MODEL --features features --draft my-draft
qwen3-asr-draft try test.wav --model $MODEL --draft my-draft
```

1. **label** lets Qwen3-ASR transcribe every chunk of audio. A file of up to 30 seconds is one chunk; a longer file is cut into pieces of speech of up to 30 seconds. The tokens are stored together with the chunk list.
2. **features** stores what the draft model will see, with one file per chunk, and then packs the files into shards.
3. **train** trains the draft model. Qwen3-ASR stays frozen and is not in memory. A run that was interrupted continues where it stopped when you start it again with the same command.
4. **evaluate** counts how many tokens Qwen3-ASR advances per round, on the last recording of each corpus, which was not trained on.
5. **try** measures real decoding.

[docs/training.md](docs/training.md) covers the data, the time and disk space each step takes and the options of `train`.

## The EAGLE-3 baseline

The technical report compares EchoDraft with an EAGLE-3 draft model, and you can train one the same way. It is our own implementation from the papers ([EAGLE-3](https://arxiv.org/abs/2503.01840), with [post-norm](https://arxiv.org/abs/2605.09992)), meant for comparison:

```bash
qwen3-asr-draft features    --model $MODEL --labels labels --out eagle3-features --design eagle3
qwen3-asr-draft train       --model $MODEL --features eagle3-features --out my-eagle3
qwen3-asr-draft evaluate    --model $MODEL --features eagle3-features --draft my-eagle3
qwen3-asr-draft export-vllm --model $MODEL --draft my-eagle3 --out my-eagle3-vllm
```

`try` does not run it: EAGLE-3 is decoded in vLLM. See the [training guide](docs/training.md#eagle-3-baseline).

## How it works

After Qwen3-ASR accepts a token, the draft model gets Qwen's final decoder state at that position, the states after layers 7, 14 and 21 of its 28, the token itself, and Qwen's hidden states at the audio positions after layer 21. One small block turns this into a guess for the next token, and the guess goes back in to make the one after it. A block is built like one of Qwen's decoder layers, but it has no self-attention: its attention looks only at the audio, so there is no cache. Queries and audio keys are rotated by their positions in Qwen's sequence, as Qwen does. The block starts as a copy of Qwen's last decoder layer. The state that goes from one guess to the next passes through an RMSNorm first (post-norm, [arXiv 2605.09992](https://arxiv.org/abs/2605.09992)); without it the state grows with every guess, and guesses beyond the trained ones go wrong. Tokens are picked with Qwen's own embedding matrix. Training uses all 151,936 tokens; the finished draft model picks among about 95,000: those of the transcripts, Chinese characters and English words. A token outside the list is never guessed, and Qwen still decides every token.

Which states it reads matters most. With the same training data and number of epochs, the 0.6B draft model advanced 3.33 tokens per round with the audio encoder's output after the projector, 3.54 with Qwen's last layer (28) and 3.89 with layer 21 (5 guesses, averaged over the six test sets; one run for layer 28, three for the others). Layers 14 to 24 were about equal. The [technical report](docs/EchoDraft-report.pdf) has all layers and both sizes.

Every choice above is an option: `features --memory-layer` picks the layer (21), and `train` has `--blocks`, `--no-rope`, `--memory aut` for the output of the audio encoder instead of Qwen's hidden states, `--carry add` to leave out the post-norm, `--no-score-vocab` and `--vocab`. The defaults are the recipe we chose.

The Taiwanese Mandarin draft models released on 2026-12-20 come from the previous recipe (`--carry add --vocab 32768`). This version loads both kinds. A version of this package from before the post-norm cannot load the new ones: it stops with a missing `out.weight`. The sizes are read from the model, so the 0.6B and the 1.7B model both work.

For Qwen3-ASR-0.6B the draft model has 21.0 million parameters, for 1.7B 71.3 million.

## Use it in your own code

`train` writes `model.safetensors` and `config.json`. On Apple Silicon, [examples/mlx_try.py](examples/mlx_try.py) runs the same files with MLX; it needs `mlx-qwen3-asr`, which is not a dependency of this package.

```python
import torch
from qwen3_asr_draft.model import Draft

draft = Draft.load("my-draft", "cuda", torch.bfloat16)
words = qwen.thinker.model.embed_tokens.weight  # qwen: your Qwen3ASRForConditionalGeneration
seen = draft.encode_audio(deep, audio_positions[None])  # once per chunk, see below
guesses = draft.guess(states, token, 5, seen, words, pos=position)  # once per round
```

`decode_chunk` in [speculate.py](src/qwen3_asr_draft/speculate.py) is a complete decoding loop of about 60 lines and a good place to start from. `Draft.guess` needs the states of one position (the last layer after the final norm, then layers 7, 14 and 21 as they are), the token Qwen just chose, and the position that token will have in Qwen's sequence. `deep` is Qwen's hidden state at the audio positions after layer `draft.config.memory_layer` (21 for the current release, 27 for the previous one), and `audio_positions` are the positions of the audio in the prompt.

## Limits

* A draft model works only with the Qwen3-ASR checkpoint it was trained for. A fine-tuned Qwen3-ASR needs its own.
* It is not an `assistant_model` for transformers. You need a decoding loop that calls it, such as `decode_chunk`.
* The gain shrinks when several chunks are decoded together, because checking extra tokens then costs more.
* Greedy decoding only, one chunk of up to 30 seconds at a time.
* `try` is a measurement and not a transcription tool: it writes no timestamps and does not carry text from one chunk to the next.
* qwen-asr, which provides the model code, pins an exact version of transformers.

## License

The code is [Apache-2.0](LICENSE); parts of it follow Qwen3-ASR, see [NOTICE](NOTICE). The released draft weights are CC BY-SA 4.0, because some of their training audio is; see their model cards. If you train your own, check the licenses of your audio and of your Qwen3-ASR checkpoint.
