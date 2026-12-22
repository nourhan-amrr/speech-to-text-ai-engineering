"""Run the real libraries on tiny RANDOM-WEIGHT models.

This checks that the adapters call each library correctly. It says nothing about
accuracy: the output is meaningless by construction.
"""

import json
from dataclasses import asdict

import pytest

from conftest import tone
from stt_app.audio.types import AudioData
from stt_app.config import Settings
from stt_app.engines.faster_whisper import FasterWhisperEngine
from stt_app.engines.openai_whisper import OpenAIWhisperEngine

AUDIO = AudioData(tone(32_000), 32_000)
VOCAB = 51_865


def test_openai_whisper_runs(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    model_module = pytest.importorskip("whisper.model")
    dims = model_module.ModelDimensions(80, 1500, 16, 2, 1, VOCAB, 448, 16, 2, 1)
    torch.manual_seed(0)
    model = model_module.Whisper(dims)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    path = tmp_path / "random.pt"
    torch.save({"dims": asdict(dims), "model_state_dict": model.state_dict()}, path)
    engine = OpenAIWhisperEngine(Settings(_env_file=None, whisper_model=str(path)))
    assert isinstance(engine.transcribe(AUDIO, "en"), str)


def test_faster_whisper_runs(tmp_path) -> None:
    pytest.importorskip("faster_whisper")
    transformers = pytest.importorskip("transformers")
    converters = pytest.importorskip("ctranslate2.converters")
    tokenizers = pytest.importorskip("tokenizers")

    config = transformers.WhisperConfig(
        vocab_size=VOCAB, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32,
    )  # fmt: skip
    hf_dir, ct2_dir = tmp_path / "hf", tmp_path / "ct2"
    transformers.WhisperForConditionalGeneration(config).save_pretrained(hf_dir)
    converters.TransformersConverter(str(hf_dir)).convert(str(ct2_dir))

    # A placeholder tokenizer with the special tokens at Whisper's real ids.
    specials = {
        50257: "<|endoftext|>", 50258: "<|startoftranscript|>", 50259: "<|en|>",
        50358: "<|translate|>", 50359: "<|transcribe|>", 50360: "<|startoflm|>",
        50361: "<|startofprev|>", 50362: "<|nospeech|>", 50363: "<|notimestamps|>",
    }  # fmt: skip
    vocab = {specials.get(i, f"w{i}"): i for i in range(VOCAB)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="w0"))
    tokenizer.add_special_tokens(list(specials.values()))
    tokenizer.save(str(ct2_dir / "tokenizer.json"))
    # CTranslate2 finds special tokens by name in its own vocabulary file.
    (ct2_dir / "vocabulary.json").write_text(json.dumps(sorted(vocab, key=vocab.__getitem__)))

    engine = FasterWhisperEngine(Settings(_env_file=None, faster_whisper_model=str(ct2_dir)))
    assert isinstance(engine.transcribe(AUDIO, "en"), str)
