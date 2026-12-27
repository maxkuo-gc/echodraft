"""Train a small draft model that makes a Qwen3-ASR model decode faster."""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from qwen3_asr_draft import __version__
from qwen3_asr_draft.errors import InputError
from qwen3_asr_draft.qwen import MEMORY_LAYER


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)  # show progress at once, also in a log file
    try:
        args.run(args)
    except InputError as error:
        raise SystemExit(f"error: {error}") from None


def _label(args: argparse.Namespace) -> None:
    from qwen3_asr_draft.audio import find_chunks
    from qwen3_asr_draft.teacher import Teacher

    chunks = find_chunks(args.audio)
    if not chunks:
        raise InputError(f"no audio files below {args.audio}")
    Teacher.load(args.model, args.device).label(chunks, args.out, args.batch)


def _features(args: argparse.Namespace) -> None:
    from qwen3_asr_draft.data import claim_design, pack
    from qwen3_asr_draft.teacher import Teacher, check_memory_layer, claim, claim_layer

    chunks = args.out / "chunks"
    claim(args.out, args.model)
    claim_design(args.out, args.design)  # `train` reads the design from here
    teacher = Teacher.load(args.model, args.device)
    if args.design == "echodraft":
        check_memory_layer(args.memory_layer, teacher.num_layers)
        claim_layer(args.out, args.memory_layer, teacher.num_layers)  # `train` reads the layer from here
    teacher.features(args.labels, chunks, args.rows, memory_layer=args.memory_layer, design=args.design)
    pack(chunks, args.out, args.shards, design=args.design)


def _train(args: argparse.Namespace) -> None:
    from qwen3_asr_draft.train import TrainConfig, train

    config = TrainConfig(
        epochs=args.epochs,
        budget=args.budget,
        max_chunks=args.max_chunks,
        guesses=args.guesses,
        blocks=args.blocks,
        vocab=args.vocab,
        score_vocab=args.score_vocab,
        carry=args.carry,
        rope=args.rope,
        memory=args.memory,
        seed=args.seed,
        stop_after=args.stop_after,
        design=args.design,
        fc_norm=args.fc_norm,
        audio_aux=args.audio_aux,
    )
    train(args.features, args.out, args.model, config, args.device)


def _evaluate(args: argparse.Namespace) -> None:
    from qwen3_asr_draft.data import common_design, every_chunk, held_out
    from qwen3_asr_draft.eagle3 import load_draft
    from qwen3_asr_draft.evaluate import report
    from qwen3_asr_draft.model import is_eagle3
    from qwen3_asr_draft.qwen import load_model
    from qwen3_asr_draft.teacher import claim

    claim(args.features, args.model)
    design, wanted = common_design([args.features]), "eagle3" if is_eagle3(args.draft) else "echodraft"
    if design != wanted:
        raise InputError(
            f"{args.draft} is an {wanted} draft model and {args.features} holds {design} features"
        )
    groups = {"all chunks": every_chunk([args.features])} if args.all else held_out([args.features])
    if not any(groups.values()):
        raise InputError("nothing is held out: every corpus has one recording. Use --all for unseen audio.")
    model = load_model(args.model, torch.float32)
    words = model.thinker.model.embed_tokens.weight.detach().to(args.device)
    print(report(load_draft(args.draft, args.device), words, groups))


def _export_vllm(args: argparse.Namespace) -> None:
    from qwen3_asr_draft.export import export_vllm
    from qwen3_asr_draft.model import is_eagle3
    from qwen3_asr_draft.qwen import load_model

    if not is_eagle3(args.draft):
        raise InputError("only EAGLE-3 draft models can be exported: vLLM has no model for EchoDraft")
    model = load_model(args.model, torch.bfloat16)
    export_vllm(args.draft, model.thinker.model.embed_tokens.weight, args.out)
    print(f"done: {args.out}")


def _try(args: argparse.Namespace) -> None:
    from qwen3_asr_draft.model import Draft, is_eagle3
    from qwen3_asr_draft.speculate import check, chunk_wavs, compare
    from qwen3_asr_draft.teacher import Teacher

    if is_eagle3(args.draft):
        raise InputError(
            "`try` cannot decode with an EAGLE-3 draft model; use `export-vllm` and run it in vLLM"
        )
    teacher = Teacher.load(args.model, args.device)
    draft = Draft.load(args.draft, args.device, teacher.dtype)
    wavs = chunk_wavs(args.audio)
    relative, same = check(teacher, wavs[0])
    print(f"own decoder loop against transformers: relative difference {relative:.5f}, same choice: {same}")
    plain, fast = compare(teacher, draft, wavs, args.guesses or draft.config.guesses)
    for name, result in (("without draft", plain), ("with draft", fast)):
        print(
            f"{name:>13}: {result.seconds:6.2f} s, decoding {result.decode_seconds:6.2f} s, "
            f"{result.tokens_per_round:.2f} tokens per round"
        )
    identical = sum(a == b for a, b in zip(plain.tokens, fast.tokens, strict=True))
    print(f"chunks with identical tokens: {identical} of {len(plain.tokens)}")
    print("\n".join(teacher.to_text(tokens) for tokens in fast.tokens))


def _positive(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("has to be 1 or more")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qwen3-asr-draft", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name: str, run: object, text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(run=run)
        command.add_argument(
            "--model", required=True, help="the Qwen3-ASR model, a Hugging Face name or a folder"
        )
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        return command

    label = add("label", _label, "1. Transcribe audio; the output is what the draft model learns from.")
    label.add_argument("--audio", type=Path, required=True, help="a folder with one subfolder per corpus")
    label.add_argument("--out", type=Path, required=True)
    label.add_argument("--batch", type=_positive, default=8, help="chunks to transcribe side by side")

    features = add("features", _features, "2. Store Qwen's states for every chunk and pack them into shards.")
    features.add_argument("--labels", type=Path, required=True)
    features.add_argument(
        "--out",
        type=Path,
        required=True,
        help="needs about 2 MB per chunk of 30 seconds, twice (eagle3: about twice as much)",
    )
    features.add_argument(
        "--design",
        choices=["echodraft", "eagle3"],
        default="echodraft",
        help="the draft model the features are for; eagle3 is the baseline",
    )
    features.add_argument("--rows", type=_positive, default=8, help="chunks to read in one step")
    features.add_argument(
        "--memory-layer",
        type=int,
        default=MEMORY_LAYER,
        help="the decoder layer whose output at the audio positions the draft model reads "
        "(21 was best among 7-28 on held-out data); `train` takes it from the features; echodraft only",
    )
    features.add_argument("--shards", type=_positive, default=64, help="files to pack the chunks into")

    train = add("train", _train, "3. Train the draft model. Run it again to continue an interrupted run.")
    train.add_argument("--features", type=Path, required=True, nargs="+", help="one or more folders")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--epochs", type=_positive, default=10)
    train.add_argument("--blocks", type=_positive, default=1)
    train.add_argument(
        "--vocab", type=int, default=0, help="train on this many of the most frequent tokens; 0 for all"
    )
    train.add_argument(
        "--no-score-vocab",
        dest="score_vocab",
        action="store_false",
        help="let the finished draft model pick among all tokens, not only those of the training answers, "
        "Chinese characters and English words",
    )
    train.add_argument(
        "--carry",
        choices=["post", "add"],
        default="post",
        help="the state passed on to the next guess: after the last norm (post) or before it (add)",
    )
    train.add_argument("--no-rope", dest="rope", action="store_false", help="no positions in the blocks")
    train.add_argument("--memory", choices=["deep", "aut"], default="deep")
    train.add_argument("--guesses", type=_positive, default=5)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--budget", type=_positive, default=640, help="padded positions of a batch at most")
    train.add_argument("--max-chunks", type=_positive, default=32, help="chunks of a batch at most")
    train.add_argument("--stop-after", type=_positive, help="stop after this many steps, to try continuing")
    train.add_argument(
        "--design", choices=["echodraft", "eagle3"], help="taken from the features; give it to make sure"
    )
    train.add_argument(
        "--fc-norm",
        choices=["learned", "rms", "none"],
        default="learned",
        help="eagle3: the RMSNorm of each layer's states before they are combined",
    )
    train.add_argument(
        "--audio-aux",
        choices=["keep", "zero"],
        default="keep",
        help="eagle3: zero hides the layers' states at the audio positions, as a control",
    )

    evaluate = add("evaluate", _evaluate, "4. Count how many tokens Qwen advances per round.")
    evaluate.add_argument("--draft", type=Path, required=True)
    evaluate.add_argument("--features", type=Path, required=True)
    evaluate.add_argument(
        "--all", action="store_true", help="use every chunk, for audio not used in training"
    )

    export = add("export-vllm", _export_vllm, "Write an EAGLE-3 draft model the way vLLM loads it.")
    export.add_argument("--draft", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)

    attempt = add("try", _try, "5. Transcribe a file with and without the draft model.")
    attempt.add_argument("audio", type=Path)
    attempt.add_argument("--draft", type=Path, required=True)
    attempt.add_argument("--guesses", type=_positive, help="per round; as many as in training by default")
    return parser
