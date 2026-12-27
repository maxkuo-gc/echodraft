"""The EAGLE-3 baseline: features and batches, the model, training and the export for vLLM."""

import copy
import json

import pytest
import torch
from conftest import CONFIG, LAYERS, WIDTH
from safetensors.torch import load_file, save_file

from qwen3_asr_draft import qwen as qwen_module
from qwen3_asr_draft import train as train_module
from qwen3_asr_draft.audio import find_chunks
from qwen3_asr_draft.cli import main
from qwen3_asr_draft.data import (
    claim_design,
    common_design,
    find_shards,
    load_eagle3_batch,
    pack,
    read_design,
    read_pack,
    shard_lengths,
)
from qwen3_asr_draft.eagle3 import Eagle3, Eagle3Config, load_draft
from qwen3_asr_draft.errors import InputError
from qwen3_asr_draft.evaluate import tokens_per_round
from qwen3_asr_draft.export import export_vllm
from qwen3_asr_draft.model import IGNORE, Draft
from qwen3_asr_draft.qwen import AUDIO, EOS, SUFFIX, eagle3_layers
from qwen3_asr_draft.teacher import read_labels
from qwen3_asr_draft.train import TrainConfig, loss_of, train

SHAPE = {"width": WIDTH, "heads": 4, "kv_heads": 2, "head_dim": 16, "hidden": 64, "aux": (2, 4, 5)}
FIRST_AUDIO = 9


def _words():
    torch.manual_seed(5)
    return torch.randn(151_936, WIDTH) * 0.5


def _random(**changes) -> Eagle3:
    torch.manual_seed(0)
    draft = Eagle3(Eagle3Config(**{**SHAPE, "guesses": 3, **changes})).eval()
    for parameter in draft.parameters():
        if parameter.dim() > 1:
            torch.nn.init.normal_(parameter, std=0.2)
    return draft


def _item(n_audio: int, tokens: list[int]) -> dict[str, torch.Tensor | int]:
    """A chunk as `read_pack` returns it: prompt, audio and answer, without the end token."""
    start = FIRST_AUDIO + n_audio + SUFFIX
    ids = torch.cat([torch.randint(0, 1000, (start,)), torch.tensor(tokens)])
    ids[FIRST_AUDIO : FIRST_AUDIO + n_audio] = AUDIO
    return {
        "aux": torch.randn(len(ids), 3, WIDTH).half(),
        "audio": torch.randn(n_audio, WIDTH).half(),
        "ids": ids,
        "tokens": torch.tensor([*tokens, EOS]),
        "first_audio": FIRST_AUDIO,
        "answer_start": start,
    }


def test_the_layers():
    assert eagle3_layers(28) == (2, 14, 25)


def test_the_batch():
    torch.manual_seed(1)
    long, short = _item(5, [10, 11, 12, 13]), _item(3, [20])
    batch = load_eagle3_batch([long, short], 2)
    n = len(long["ids"])
    assert batch.win[0].tolist() == [long["answer_start"] - 1 + i for i in range(5)]
    assert batch.next_ids[0, : n - 1].tolist() == long["ids"][1:].tolist()
    assert batch.next_ids[0, n - 1] == EOS
    assert batch.next_audio[0].nonzero()[:, 0].tolist() == list(range(FIRST_AUDIO - 1, FIRST_AUDIO + 4))
    assert batch.aux_audio[0].nonzero()[:, 0].tolist() == list(range(FIRST_AUDIO, FIRST_AUDIO + 5))
    assert batch.step_ids[0, 0].tolist() == [10, 11] and batch.targets[0, 0].tolist() == [11, 12]
    assert batch.targets[0, 3].tolist() == [EOS, IGNORE]
    assert (batch.targets[1, 2:] == IGNORE).all()
    assert batch.mask[0, 0, 0].sum() == long["answer_start"], "keys up to the position that chose the token"
    assert len(batch.audio) == 5 + 3


def _decode_one_by_one(draft, item, words, position, steps, fed=None):
    """What decoding with a cache computes at one answer position: the keys of the sequence up to it, then
    one more key for every guess. `fed` are the tokens read at each step; without it, the guesses."""
    repeat = draft.config.heads // draft.config.kv_heads
    n = position + 1
    following = torch.cat([item["ids"], torch.tensor([EOS])])[1 : n + 1]
    embedded = words[following]
    heard = following == AUDIO
    embedded[heard] = item["audio"][: int(heard.sum())].float()
    hidden_all = draft.fuse(item["aux"][:n])[None]
    pos = torch.arange(n)[None]
    keys, values = draft.keys_values(draft.layer_input(embedded[None], hidden_all), pos)
    hidden, token = hidden_all[:, -1:], embedded[-1:][None]
    guessed = []
    for step in range(steps):
        x = draft.layer_input(token, hidden)
        at = torch.tensor([[position + step]])
        if step:
            k, v = draft.keys_values(x, at)
            keys, values = torch.cat([keys, k], dim=2), torch.cat([values, v], dim=2)
        seen = torch.nn.functional.scaled_dot_product_attention(
            draft.query(x, at),
            keys.repeat_interleave(repeat, dim=1),
            values.repeat_interleave(repeat, dim=1),
        )
        hidden = draft.finish(seen, hidden)
        normed = draft.norm(hidden)
        hidden = normed if draft.config.carry == "post" else hidden
        guess = draft.pick(normed[0, 0], draft.out_words(words))
        guessed.append(int(guess))
        next_token = guess if fed is None else fed[step]
        token = words[next_token][None, None]
    return guessed


@pytest.mark.parametrize("vocab", [0, 40])
@pytest.mark.parametrize("carry", ["add", "post"])
@pytest.mark.parametrize("fc_norm", ["learned", "rms", "none"])
def test_the_training_pass_agrees_with_guessing_one_step_at_a_time(vocab, carry, fc_norm):
    draft, words = _random(vocab=vocab, carry=carry, fc_norm=fc_norm), _words()
    if vocab:
        draft.set_vocab(torch.randperm(1000)[:vocab])
    torch.manual_seed(2)
    item = _item(6, [1, 2, 3, 4])
    # a longer chunk beside it: its padding must not change anything
    batch = load_eagle3_batch([item, _item(9, list(range(9)))], 3)
    with torch.no_grad():
        out_words = draft.out_words(words)
        trained = torch.stack([draft.pick(o, out_words) for o in draft(batch, words)], dim=2)[0]
        for i in range(len(item["tokens"])):
            position = item["answer_start"] - 1 + i
            fed = [*batch.step_ids[0, i, 1:].tolist(), 0]
            assert _decode_one_by_one(draft, item, words, position, 3, fed) == trained[i].tolist()
            # feeding its own guesses: the same as training on them as the true tokens
            own = _decode_one_by_one(draft, item, words, position, 3)
            step_ids = batch.step_ids.clone()
            step_ids[0, i, 1:] = torch.tensor(own[:2])
            again = load_eagle3_batch([item, _item(9, list(range(9)))], 3)
            again.step_ids, again.aux, again.audio = step_ids, batch.aux, batch.audio
            assert [int(draft.pick(o, out_words)[0, i]) for o in draft(again, words)] == own


def test_zeroed_audio_states_are_not_read():
    words = _words()
    torch.manual_seed(2)
    item = _item(6, [1, 2, 3])
    other = {**item, "aux": item["aux"].clone()}
    other["aux"][FIRST_AUDIO : FIRST_AUDIO + 6] = torch.randn(6, 3, WIDTH).half()
    for audio_aux, same in (("zero", True), ("keep", False)):
        draft = _random(audio_aux=audio_aux)
        with torch.no_grad():
            first, second = (draft(load_eagle3_batch([x], 3), words)[0] for x in (item, other))
        assert torch.equal(first, second) == same


def test_save_and_load(tmp_path):
    draft = _random(vocab=30, audio_aux="zero", base_model="tiny")
    draft.set_vocab(torch.randperm(5000)[:30])
    draft.save(tmp_path)
    again = load_draft(tmp_path)
    assert isinstance(again, Eagle3) and again.config == draft.config
    assert torch.equal(again.to_draft, draft.to_draft)
    for name, tensor in again.state_dict().items():
        torch.testing.assert_close(tensor, draft.state_dict()[name], atol=1e-2, rtol=1e-2)
    with pytest.raises(InputError, match="EAGLE-3"):
        Draft.load(tmp_path)


def _research_config(folder, **changes):
    """Rewrite config.json the way the scripts before this package wrote it."""
    content = json.loads((folder / "config.json").read_text())
    for name in ("model_type", "dtype", "base_model"):
        del content[name]
    content |= {"arch": "eagle3", "memory": "none", "fixed": False, **changes}
    (folder / "config.json").write_text(json.dumps(content))


def test_the_older_config_loads(tmp_path):
    draft = _random()
    draft.save(tmp_path)
    _research_config(tmp_path, fc_norm="learn")
    assert load_draft(tmp_path).config == draft.config
    content = json.loads((tmp_path / "config.json").read_text())
    del content["carry"], content["fc_norm"]
    (tmp_path / "config.json").write_text(json.dumps(content))
    save_file(
        {k: v for k, v in load_file(tmp_path / "model.safetensors").items() if not k.startswith("fcn.")},
        tmp_path / "model.safetensors",
    )
    old = Eagle3.load(tmp_path).config
    assert (old.carry, old.fc_norm) == ("add", "none"), "settings from before these existed"


@pytest.mark.parametrize(
    "changes", [{"memory": "deep"}, {"fixed": True}, {"carry": "norm"}, {"arch": "x"}, {"new_thing": 1}]
)
def test_settings_the_package_does_not_have_are_an_error(tmp_path, changes):
    _random().save(tmp_path)
    _research_config(tmp_path, **changes)
    with pytest.raises(InputError):
        Eagle3.load(tmp_path)


@pytest.fixture
def eagle3_chunks(tmp_path):
    """Chunk files as `features --design eagle3` writes them, whose text counts up."""
    torch.manual_seed(0)
    folder = tmp_path / "eagle3-chunks"
    folder.mkdir()
    for corpus in ("a", "b"):
        for recording in range(3):
            for index in range(4):
                first, n = int(torch.randint(0, 50, ())), 10 + index
                item = _item(7 + index, list(range(first, first + n)))
                stored = {name: item[name] for name in ("aux", "audio", "ids", "tokens")}
                save_file(
                    stored,
                    folder / f"{corpus}{recording}__{index:03d}.safetensors",
                    metadata={"corpus": corpus, "recording": f"{corpus}{recording}"},
                )
    return folder


def _pack(chunks, folder, shards=2):
    pack(chunks, folder, shards=shards, log=lambda line: None, design="eagle3")
    return folder


def test_pack_and_read(eagle3_chunks, tmp_path):
    folder = _pack(eagle3_chunks, tmp_path / "features")
    assert read_design(folder) == "eagle3"
    names = [p.name[: -len(".index.json")] for p in folder.glob("*.index.json")]
    read = [x for name in names for x in read_pack(folder, name)]
    originals = [load_file(path) for path in eagle3_chunks.glob("*.safetensors")]
    assert len(read) == len(originals) == 24
    for item in read:
        (same,) = [o for o in originals if torch.equal(o["aux"], item["aux"])]
        assert all(torch.equal(item[name], same[name]) for name in ("audio", "ids", "tokens"))
        assert item["first_audio"] == FIRST_AUDIO
        assert item["answer_start"] + len(item["tokens"]) - 1 == len(item["ids"])
    where = find_shards([folder])
    assert sorted(n for lengths in shard_lengths(where).values() for n in lengths) == sorted(
        len(item["tokens"]) for name in where for item in read_pack(*where[name])
    )


def _loud(model):
    loud = copy.deepcopy(model)
    loud.thinker.model.embed_tokens.weight.mul_(20)
    return loud


def test_training_lowers_the_loss(eagle3_chunks, tmp_path, model, monkeypatch):
    model = _loud(model)
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    folder = _pack(eagle3_chunks, tmp_path / "features")
    config = TrainConfig(epochs=30, guesses=3, vocab=64, warmup_steps=5, log_every=30, learning_rate=3e-3)
    lines: list[str] = []
    trained = train([folder], tmp_path / "out", "tiny", config, "cpu", lines.append)
    assert isinstance(trained, Eagle3)
    assert trained.config.aux == (2, 4, 5) and trained.config.base_model == "tiny"
    assert (trained.config.carry, trained.config.fc_norm) == ("post", "learned")
    assert trained.config.vocab == len(trained.vocab_ids) <= 64
    items = read_pack(*next(iter(find_shards([folder]).values())))[:8]
    words = model.thinker.model.embed_tokens.weight.detach()
    start, _ = train_module.new_eagle3("tiny", config, trained.vocab_ids.tolist())
    start.set_vocab(trained.vocab_ids)
    batch = trained.batch(items)
    assert loss_of(trained, batch, words).item() < loss_of(start, batch, words).item() / 2
    assert any("| held out a | 4 |" in line for line in lines)
    result = tokens_per_round(trained, words, items)
    assert 1 <= result[1] <= result[2] <= result[3] <= 4


def test_training_continues_where_it_stopped(eagle3_chunks, tmp_path, model, monkeypatch):
    model = _loud(model)
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    folder = _pack(eagle3_chunks, tmp_path / "features", shards=4)
    common = {"epochs": 3, "guesses": 2, "vocab": 64, "budget": 130, "log_every": 1000, "seed": 1}
    straight = train([folder], tmp_path / "straight", "tiny", TrainConfig(**common), "cpu", lambda line: None)
    out = tmp_path / "split"
    lines: list[str] = []
    train([folder], out, "tiny", TrainConfig(**common, stop_after=4), "cpu", lines.append)
    resumed = train([folder], out, "tiny", TrainConfig(**common, design="eagle3"), "cpu", lines.append)
    assert any(line.startswith("continuing from") for line in lines)
    for name, tensor in straight.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[name], tensor, atol=1e-5, rtol=1e-4, msg=name)
    with pytest.raises(InputError, match="other settings"):
        train([folder], out, "tiny", TrainConfig(**common, fc_norm="rms"), "cpu", lambda line: None)


def test_an_echodraft_run_saves_the_same_settings_as_before(chunk_files, tmp_path, model, monkeypatch):
    """So that a run that was saved before there were two designs still continues."""
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    folder = tmp_path / "features"
    pack(chunk_files, folder, shards=2, log=lambda line: None)
    config = TrainConfig(epochs=1, guesses=2, vocab=64, budget=130, log_every=1000)
    train([folder], tmp_path / "out", "tiny", config, "cpu", lambda line: None)
    settings = torch.load(tmp_path / "out" / "latest.pt")["settings"]
    assert set(settings) == {
        *("epochs", "budget", "max_chunks", "learning_rate", "warmup_steps", "guesses", "decay"),
        *("blocks", "vocab", "score_vocab", "carry", "rope", "memory", "seed"),
    }


def test_designs_are_not_mixed(eagle3_chunks, chunk_files, tmp_path, model, monkeypatch):
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    eagle3 = _pack(eagle3_chunks, tmp_path / "eagle3")
    echo = tmp_path / "echo"
    pack(chunk_files, echo, shards=2, log=lambda line: None)
    (echo / "design.txt").unlink()  # as written before there was a note
    assert read_design(echo) == "echodraft"
    with pytest.raises(InputError, match="different designs"):
        common_design([eagle3, echo])
    with pytest.raises(InputError, match="holds echodraft features"):
        claim_design(echo, "eagle3")
    with pytest.raises(InputError, match="holds eagle3 features"):
        pack(chunk_files, eagle3, shards=2, log=lambda line: None)
    quiet = lambda line: None  # noqa: E731
    for folders, config, message in (
        ([eagle3, echo], TrainConfig(), "different designs"),
        ([eagle3], TrainConfig(design="echodraft"), "are for eagle3"),
        ([echo], TrainConfig(design="eagle3"), "are for echodraft"),
        ([eagle3], TrainConfig(blocks=2, rope=False), "blocks, rope is not an option of eagle3"),
        ([echo], TrainConfig(audio_aux="zero"), "audio_aux is not an option of echodraft"),
    ):
        with pytest.raises(InputError, match=message):
            train(folders, tmp_path / "out", "tiny", config, "cpu", quiet)
    assert not (tmp_path / "out").exists()


def test_an_interrupted_run_without_a_note_is_echodraft(tmp_path):
    (tmp_path / "chunks").mkdir()
    (tmp_path / "chunks" / "a__1.wav.safetensors").write_bytes(b"")
    with pytest.raises(InputError, match="holds echodraft features"):
        claim_design(tmp_path, "eagle3")
    assert not (tmp_path / "design.txt").exists()


def test_the_commands(teacher, model, write_wav, tmp_path, monkeypatch, capsys):
    from qwen3_asr_draft import audio
    from qwen3_asr_draft import teacher as teacher_module

    monkeypatch.setattr(teacher_module.Teacher, "load", lambda name, device: teacher)
    monkeypatch.setattr(train_module, "load_model", lambda name, dtype: model)
    monkeypatch.setattr(qwen_module, "load_model", lambda name, dtype: model)
    monkeypatch.setattr(train_module, "load_vocabulary", lambda name: {})
    monkeypatch.setattr(audio, "CLIPS_PER_GROUP", 2)
    for index in range(4):
        write_wav(f"talks/{index}.wav", 2 + index)
    labels, features, draft = (str(tmp_path / name) for name in ("labels", "features", "draft"))
    common = ["--model", "tiny", "--device", "cpu"]
    main(["label", *common, "--audio", str(tmp_path / "audio"), "--out", labels])
    store = ["features", *common, "--labels", labels, "--out", features, "--shards", "2"]
    main([*store, "--design", "eagle3"])
    assert not (tmp_path / "features" / "memory-layer.txt").exists()
    with pytest.raises(SystemExit, match="holds eagle3 features"):
        main(store)
    _check_stored(teacher, tmp_path)
    main(["train", *common, "--features", features, "--out", draft, "--epochs", "1", "--guesses", "2"])
    assert load_draft(tmp_path / "draft" / "epoch1").config.vocab == 0
    assert load_draft(draft).config.vocab > 0, "the finished one has a token list, as for EchoDraft"
    capsys.readouterr()
    main(["evaluate", *common, "--draft", draft, "--features", features])
    assert "| held out talks | 2 |" in capsys.readouterr().out
    main(["export-vllm", *common, "--draft", draft, "--out", str(tmp_path / "vllm")])
    assert (tmp_path / "vllm" / "model.safetensors").exists()
    with pytest.raises(SystemExit, match="export-vllm"):
        main(["try", *common, "x.wav", "--draft", draft])


def _check_stored(teacher, tmp_path):
    """The stored states against the plain transformers forward pass, one chunk alone."""
    label = read_labels(tmp_path / "labels" / "labels.jsonl")[0]
    item = load_file(tmp_path / "features" / "chunks" / f"{label['id']}.safetensors")
    (chunk,) = [c for c in find_chunks(tmp_path / "audio") if c.id == label["id"]]
    batch = teacher.inputs([chunk.read()])
    ids = torch.cat([batch["input_ids"][0], torch.tensor(label["tokens"])])
    assert item["ids"].tolist() == ids.tolist()
    assert item["tokens"].tolist() == [*label["tokens"], EOS]
    batch["input_ids"], batch["attention_mask"] = ids[None], torch.ones_like(ids[None])
    hidden = teacher.thinker(**batch, output_hidden_states=True, use_cache=False).hidden_states
    assert item["aux"].shape == (len(ids), 3, WIDTH)
    for column, layer in enumerate(eagle3_layers(LAYERS)):
        torch.testing.assert_close(item["aux"][:, column].float(), hidden[layer][0], atol=1e-2, rtol=2e-3)
    assert len(item["audio"]) == int((ids == AUDIO).sum())


@pytest.mark.parametrize("vocab", [0, 30])
@pytest.mark.parametrize("carry,fc_norm", [("post", "learned"), ("add", "rms"), ("add", "none")])
def test_export_for_vllm(tmp_path, vocab, carry, fc_norm):
    draft, words = _random(vocab=vocab, carry=carry, fc_norm=fc_norm), _words()
    ids = torch.randperm(5000)[:vocab]
    if vocab:
        draft.set_vocab(ids)
    draft.save(tmp_path / "draft")
    export_vllm(tmp_path / "draft", words, tmp_path / "out")
    weights = load_file(tmp_path / "out" / "model.safetensors")
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    # the names llama_eagle3.py of vLLM loads, before it stacks q/k/v and gate/up
    layer = (
        *("input_layernorm", "hidden_norm", "post_attention_layernorm"),
        *(f"self_attn.{p}_proj" for p in "qkvo"),
        *(f"mlp.{p}_proj" for p in ("gate", "up", "down")),
    )
    expected = {"fc.weight", "norm.weight", "lm_head.weight", *(f"midlayer.{n}.weight" for n in layer)}
    if vocab:
        expected.add("d2t")
    if fc_norm != "none":
        expected |= {f"fc_norm.{i}.weight" for i in range(3)}
    assert set(weights) == expected
    assert weights["fc.weight"].shape == (WIDTH, 3 * WIDTH)
    assert weights["midlayer.self_attn.q_proj.weight"].shape == (4 * 16, 2 * WIDTH)
    assert weights["midlayer.self_attn.k_proj.weight"].shape == (2 * 16, 2 * WIDTH)
    assert weights["midlayer.self_attn.o_proj.weight"].shape == (WIDTH, 4 * 16)
    assert weights["lm_head.weight"].shape == (vocab or 151_936, WIDTH)
    assert config["draft_vocab_size"] == (vocab or 151_936) and config["vocab_size"] == 151_936
    assert config["norm_output"] == (carry == "post") and config["fc_norm"] == (fc_norm != "none")
    assert config["eagle_aux_hidden_state_layer_ids"] == [2, 4, 5]
    if vocab:
        assert (torch.arange(vocab) + weights["d2t"]).tolist() == ids.tolist()
        torch.testing.assert_close(weights["lm_head.weight"], words[ids].bfloat16())
    if fc_norm == "rms":
        assert (weights["fc_norm.0.weight"] == 1).all()
    if fc_norm == "learned":
        torch.testing.assert_close(weights["fc_norm.2.weight"], draft.fcn[2].weight.detach().half())


def test_what_cannot_be_exported(tmp_path):
    _random(audio_aux="zero").save(tmp_path / "zero")
    with pytest.raises(InputError, match="cannot zero"):
        export_vllm(tmp_path / "zero", _words(), tmp_path / "out")
    _random().save(tmp_path / "draft")
    with pytest.raises(InputError, match="width"):
        export_vllm(tmp_path / "draft", torch.zeros(10, 2 * WIDTH), tmp_path / "out")
    Draft(CONFIG).save(tmp_path / "echo")
    with pytest.raises(SystemExit, match="only EAGLE-3"):
        main(["export-vllm", "--model", "m", "--draft", str(tmp_path / "echo"), "--out", "o"])
