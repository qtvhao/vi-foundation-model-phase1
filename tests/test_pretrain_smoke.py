import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vifm.pretrain.data import TokenStream, write_tokens  # noqa: E402
from vifm.pretrain.model import GPT, GPTConfig, approx_params, ladder_config, train_flops_per_token  # noqa: E402
from vifm.pretrain.train import train, wsd_lr  # noqa: E402

TINY = GPTConfig(vocab_size=64, n_layer=2, d_model=32, n_head=4, seq_len=16)


@pytest.fixture
def periodic_tokens(tmp_path):
    path = str(tmp_path / "toks.bin")
    write_tokens(path, np.tile(np.arange(10), 2000))
    return path


def test_stop_and_resume_learns(periodic_tokens, tmp_path):
    ckpt = str(tmp_path / "ckpt.pt")
    kw = dict(cfg=TINY, total_steps=80, batch_size=8, accum=1, peak_lr=1e-2, warmup=5, device="cpu", log=lambda *_: None)
    first = train(periodic_tokens, ckpt, max_steps=60, **kw)      # simulated Colab disconnect at step 60
    assert first["step"] == 60
    second = train(periodic_tokens, ckpt, **kw)                    # resume from checkpoint
    assert second["step"] == 80 and len(second["losses"]) == 20
    assert first["losses"][0] > 3.0 and second["losses"][-1] < 0.5   # learns the periodic sequence


def test_stream_is_deterministic(periodic_tokens):
    a, b = TokenStream(periodic_tokens, 16, 4, seed=3), TokenStream(periodic_tokens, 16, 4, seed=3)
    assert torch.equal(a.batch(7)[0], b.batch(7)[0])
    x, y = a.batch(0)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_param_count_matches_analytic():
    cfg = ladder_config("S1")  # at tiny widths SwiGLU rounding to 64 distorts the 12*L*d^2 estimate
    counts = GPT(cfg).param_counts()
    approx = approx_params(cfg)
    assert counts["total"] - counts["non_embedding"] == cfg.vocab_size * cfg.d_model
    assert abs(counts["non_embedding"] - approx["non_embedding"]) / approx["non_embedding"] < 0.01


def test_s5_flops_match_review_table():
    cfg = ladder_config("S5")
    assert abs(approx_params(cfg)["total"] - 164.2e6) < 0.1e6
    assert abs(train_flops_per_token(cfg) - 1.14e9) < 0.01e9


def test_wsd_shape():
    assert wsd_lr(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert wsd_lr(50, 100, 1.0, 10) == 1.0
    assert wsd_lr(99, 100, 1.0, 10) < 0.1
