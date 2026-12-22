import pytest

from conftest import NOTEBOOK, FakeEngine
from stt_app.cli import main
from stt_app.engines import EngineRegistry
from stt_app.errors import InvalidRequestError
from stt_app.evaluation.benchmark import run_benchmark
from stt_app.evaluation.dataset import load_manifest, load_voxcanvas
from stt_app.evaluation.metrics import error_rates, real_time_factor
from stt_app.evaluation.notebook import baseline_report, extract_sample_audio, saved_transcripts
from stt_app.evaluation.report import to_markdown, write_report
from stt_app.evaluation.text import normalize_notebook, normalize_standard
from stt_app.services.transcription import TranscriptionService


def test_normalizers() -> None:
    assert normalize_notebook("Face-to-face!") == "facetoface"
    assert normalize_standard("*Face-to-face*,  it\u2019s!") == "face to face it's"
    assert normalize_standard("مَرْحَبًا، بِكُمْ") == "مرحبا بكم"


def test_known_error_rates() -> None:
    rates = error_rates(["the cat sat"], ["the cat sit"])
    assert rates.wer == pytest.approx(1 / 3)
    assert rates.cer == pytest.approx(1 / 11)
    assert error_rates(["a b"], [""]).wer == 1.0


@pytest.mark.parametrize("refs,hyps", [([], []), (["a"], []), (["!!"], ["a"])])
def test_invalid_scoring_input(refs, hyps) -> None:
    with pytest.raises(InvalidRequestError):
        error_rates(refs, hyps)


def test_rtf() -> None:
    assert real_time_factor(1, 4) == 0.25
    with pytest.raises(ValueError):
        real_time_factor(1, 0)


def test_notebook_wer_is_reproduced() -> None:
    assert len(saved_transcripts(NOTEBOOK)) == 20
    rows = {(r["preprocessing"], r["normalizer"]): r for r in baseline_report(NOTEBOOK)["results"]}
    # The values printed in notebook section 7.3.
    assert round(rows["normalize", "notebook"]["wer"] * 100, 2) == 15.55
    assert round(rows["bandpass_normalize", "notebook"]["wer"] * 100, 2) == 16.47


def test_notebook_audio_extraction(tmp_path) -> None:
    target = tmp_path / "clip.wav"
    assert extract_sample_audio(NOTEBOOK, target).startswith("No, it's not overrated")
    assert target.read_bytes()[:4] == b"RIFF"


def make_manifest(tmp_path, wav):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"audio_path,reference\n{wav.name},hello world\nmissing.wav,x\n")
    return load_manifest(manifest)


def test_benchmark_counts_failures(tmp_path, wav, service) -> None:
    report = run_benchmark(service, make_manifest(tmp_path, wav), ["fake"], ["none"])
    row = report["summary"][0]
    assert (row["evaluated"], row["failed"], row["wer"]) == (1, 1, 0.0)
    assert row["rtf"] > 0
    json_path, md_path = write_report(report, tmp_path / "out")
    assert json_path.exists() and "| fake |" in md_path.read_text()


def test_benchmark_without_a_model_reports_na(tmp_path, wav, settings, monkeypatch) -> None:
    engine = FakeEngine()
    monkeypatch.setattr(engine, "module", "not_a_real_module")
    service = TranscriptionService(settings, EngineRegistry([engine]))
    report = run_benchmark(service, make_manifest(tmp_path, wav), ["fake"], ["none"])
    assert report["summary"][0]["wer"] is None
    assert "n/a" in to_markdown(report)


def test_manifest_columns(tmp_path) -> None:
    path = tmp_path / "m.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(InvalidRequestError):
        load_manifest(path)


def test_cli_baseline(capsys) -> None:
    assert main(["baseline", "--notebook", str(NOTEBOOK)]) == 0
    assert '"samples": 20' in capsys.readouterr().out
    assert main(["baseline", "--notebook", "missing.ipynb"]) == 1


def test_voxcanvas_loader_with_local_rows(tmp_path, wav, monkeypatch) -> None:
    """Uses the real ``datasets`` API with local rows in place of the download."""
    datasets = pytest.importorskip("datasets")
    row = {"language": "en", "original_text": "hi",
           "original_audio": {"bytes": wav.read_bytes(), "path": "a.wav"}}  # fmt: skip
    row["synthetic_audio"] = row["original_audio"]  # a second audio column, as in VoxCanvas
    rows = [row, {**row, "language": "fr"}, row]
    features = datasets.Features(
        {
            "language": datasets.Value("string"),
            "original_text": datasets.Value("string"),
            "original_audio": datasets.Audio(),
            "synthetic_audio": datasets.Audio(),
        }
    )
    local = datasets.Dataset.from_list(rows, features=features).to_iterable_dataset()
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: local)
    samples = load_voxcanvas(tmp_path / "out", limit=5)
    assert [s.reference for s in samples] == ["hi", "hi"]
    assert all(s.audio_path.is_file() for s in samples)
