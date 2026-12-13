import importlib
import importlib.util
from pathlib import Path

import polars as pl
import pytest
import torch


def module(name):
    assert importlib.util.find_spec(f"avito_5090.{name}"), f"missing implementation: {name}"
    return importlib.import_module(f"avito_5090.{name}")


def test_submission_exact_keys_dtype_and_finite(tmp_path):
    check = module("submission").check_submission
    keys = pl.DataFrame({"feed_id": [1, 1, 2], "item_id": [11, 12, 20], "score": [0., 0., 0.]},
                        schema={"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32})
    template, pred = tmp_path / "template.parquet", tmp_path / "pred.parquet"
    keys.write_parquet(template)
    keys.reverse().with_columns(pl.Series("score", [.5, .3, .7], dtype=pl.Float32)).write_parquet(pred)
    assert check(pred, template)["rows"] == 3
    for bad in (keys.head(2), pl.concat([keys.head(2), keys.head(1)]),
                keys.with_columns(pl.lit(float("nan"), dtype=pl.Float32).alias("score")),
                keys.with_columns(pl.col("feed_id").cast(pl.Int64)),
                keys.with_columns((pl.col("item_id") + 100).alias("item_id"))):
        bad.write_parquet(pred)
        with pytest.raises(ValueError):
            check(pred, template)


def test_checkpoint_rng_and_safe_reload(tmp_path):
    checkpoint = module("checkpoint")
    path = tmp_path / "state.pt"
    torch.manual_seed(77)
    rng = checkpoint.capture_rng()
    next_value = torch.rand(4)
    checkpoint.save_atomic({"version": 1, "rng": rng, "tensor": torch.arange(4)}, path)
    loaded = checkpoint.load_checkpoint(path)
    checkpoint.restore_rng(loaded["rng"])
    torch.testing.assert_close(torch.rand(4), next_value)


def test_full_training_reload_predict_and_resume(tmp_path):
    engine = module("engine")
    from avito_5090.config import Config, ModelConfig, TrainConfig
    from tests.fixtures import make_competition
    data = make_competition(tmp_path / "data", feeds_per_split=5)
    cfg = Config(ModelConfig(width=16, layers=2, mixer_depth=2, history_layers=1, set_layers=1,
                             heads=4, user_buckets=32, item_buckets=64, id_dim=8, fmb_rank=4,
                             checkpoint_blocks=True, peers=2),
                 TrainConfig(epochs=1, batch_size=2, accumulate_feeds=4, threads=2, device="cpu",
                             precision="fp32", warmup_steps=1, buffer_size=4))
    output = tmp_path / "run"
    result = engine.train(data, output, cfg)
    assert result["epochs_completed"] == 1
    assert (output / "best.pt").is_file() and (output / "last.pt").is_file()
    metrics = engine.evaluate(data, output / "best.pt", device="cpu")
    assert metrics["groups"] == 5 and 0 <= metrics["ndcg"] <= 1
    pred = output / "submission.parquet"
    engine.predict(data, output / "best.pt", pred, Path(data) / "sample_submission.parquet", device="cpu")
    assert module("submission").check_submission(pred, Path(data) / "sample_submission.parquet")["rows"] > 0
    resumed = engine.train(data, output, None, resume=output / "last.pt", epochs=2)
    assert resumed["epochs_completed"] == 2


def test_epoch_boundary_resume_matches_uninterrupted_weights(tmp_path, monkeypatch):
    engine = module("engine")
    from avito_5090.config import Config, ModelConfig, TrainConfig
    from avito_5090.checkpoint import load_checkpoint
    from tests.fixtures import make_competition
    data = make_competition(tmp_path / "data", feeds_per_split=5)
    def config():
        return Config(ModelConfig(width=16, layers=1, history_layers=1, set_layers=1, heads=4,
                                  user_buckets=32, item_buckets=64, id_dim=8, fmb_rank=4, dropout=.1),
                      TrainConfig(epochs=2, batch_size=2, accumulate_feeds=4, threads=2, device="cpu",
                                  precision="fp32", warmup_steps=1, buffer_size=4))
    continuous = tmp_path / "continuous"
    interrupted = tmp_path / "interrupted"
    engine.train(data, continuous, config())
    save = engine.save_atomic
    class SimulatedInterruption(Exception):
        pass
    def interrupt_after_last(value, path):
        save(value, path)
        if Path(path).name == "last.pt" and value["epoch"] == 1:
            raise SimulatedInterruption()
    monkeypatch.setattr(engine, "save_atomic", interrupt_after_last)
    with pytest.raises(SimulatedInterruption):
        engine.train(data, interrupted, config())
    monkeypatch.setattr(engine, "save_atomic", save)
    engine.train(data, interrupted, None, resume=interrupted / "last.pt")
    a, b = load_checkpoint(continuous / "last.pt"), load_checkpoint(interrupted / "last.pt")
    assert a["step"] == b["step"]
    for key in a["state_dict"]:
        torch.testing.assert_close(a["state_dict"][key], b["state_dict"][key], atol=0, rtol=0)
    for key in a["ema"]:
        torch.testing.assert_close(a["ema"][key], b["ema"][key], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fp16 GradScaler regression")
def test_fp16_overflow_backs_off_instead_of_aborting(tmp_path):
    engine = module("engine")
    from avito_5090.config import Config, ModelConfig, TrainConfig
    from tests.fixtures import make_competition
    data = make_competition(tmp_path / "data", feeds_per_split=1)
    cfg = Config(ModelConfig(width=16, layers=1, history_layers=1, set_layers=1, heads=4,
                             user_buckets=32, item_buckets=64, id_dim=8, fmb_rank=4, peers=2),
                 TrainConfig(epochs=1, batch_size=1, accumulate_feeds=1, threads=2, device="cuda",
                             precision="fp16", list_weight=100000., lambda_weight=0., bce_weight=0.))
    result = engine.train(data, tmp_path / "run", cfg)
    assert result["history"][0]["skipped_overflow_updates"] >= 1
    assert result["history"][0]["step"] == 0
    state = module("checkpoint").load_checkpoint(tmp_path / "run/last.pt")
    for key in state["ema"]:
        torch.testing.assert_close(state["ema"][key], state["state_dict"][key], atol=0, rtol=0)
    # fp16 训练状态可按文档 --device cpu 载入，推理回退到 fp32。
    assert engine.evaluate(data, tmp_path / "run/best.pt", device="cpu")["groups"] == 1
