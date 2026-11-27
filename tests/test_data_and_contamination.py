import unicodedata

import numpy as np
import pytest

from vifm.data.dedup import dedup, estimated_jaccard, minhash, shingles
from vifm.data.normalize import match_key, nfc
from vifm.evals.contamination import report

DOC = ("Mô hình ngôn ngữ nhỏ có thể chạy trên máy tính cá nhân nếu được lượng tử hóa hợp lý "
       "và được đánh giá bằng bộ câu hỏi kiểm tra tự động với khoảng tin cậy rõ ràng cho từng kết quả.")


def test_nfd_and_old_tone_style_share_a_key():
    nfd = unicodedata.normalize("NFD", "Thuỷ hoà")
    assert nfc(nfd) == "Thuỷ hoà"
    assert match_key(nfd) == match_key("thủy hòa")


def test_near_duplicate_detected_and_unrelated_not():
    variant = unicodedata.normalize("NFD", DOC.replace("hợp lý", "hợp lí"))
    a, b = minhash(shingles(DOC)), minhash(shingles(variant))
    other = minhash(shingles("Hôm nay trời mưa to ở Hà Nội và đường phố ngập nước suốt buổi chiều tối."))
    assert estimated_jaccard(a, b) >= 0.7
    assert estimated_jaccard(a, other) < 0.2


def test_dedup_keeps_one_per_cluster():
    docs = {"a": DOC, "b": DOC + " Thêm một câu.", "c": "Một văn bản hoàn toàn khác về nông nghiệp và thời tiết miền Trung năm nay."}
    kept = dedup(docs)
    assert "c" in kept and len(kept) == 2 and "b" in kept  # longest of the near-dup pair survives


def test_contamination_ngram_and_short_items():
    evals = {"long": {"x1": DOC, "x2": "Một câu hỏi khác hẳn không xuất hiện ở đâu trong dữ liệu huấn luyện cả, dài đủ mười ba âm tiết."},
             "short": {"s1": "Ước nguyên tố lớn nhất của 8139881 là gì?", "s2": "Ước nguyên tố lớn nhất của 77 là gì?"}}
    train_lines = ["blah " + DOC.upper() + " blah", "ước nguyên tố lớn nhất của 8139881 là gì? đáp án 5003"]
    r = report(evals, {"shard0": train_lines})
    assert r["long"]["contaminated"] == ["x1"] and r["long"]["clean"] == 1
    assert r["short"]["contaminated"] == ["s1"]


def test_scaling_fit_recovers_known_law():
    pytest.importorskip("scipy")
    from vifm.scaling.fit import fit, g3_pass, naive_prediction, predict

    true = (np.log(400.0), np.log(600.0), np.log(1.7), 0.34, 0.28)
    N = np.repeat([23e6, 42e6, 70e6, 110e6], 3)
    D = np.concatenate([[n * 20 * f for f in (0.25, 0.5, 1.0)] for n in (23e6, 42e6, 70e6, 110e6)])
    rng = np.random.default_rng(0)
    L = predict(true, N, D) * (1 + 0.003 * rng.standard_normal(len(N)))
    th = fit(N, D, L)
    target = predict(true, 164e6, 3.28e9)
    point = float(predict(th, 164e6, 3.28e9))
    assert abs(point - target) / target < 0.02
    C = N[2::3] * D[2::3] * 6
    naive = naive_prediction(C, L[2::3], 6 * 164e6 * 3.28e9)
    res = g3_pass(target, point, (point * 0.98, point * 1.02), naive, seed_std=0.005)
    assert "relative_error" in res and isinstance(res["pass"], bool)
