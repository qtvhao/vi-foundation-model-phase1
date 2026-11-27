# Review độc lập

Repo này được review bởi 29 chuyên gia tư vấn HHLab với vai trò khác nhau. Mỗi review được lưu nguyên văn (`<vai-trò>.md`), kèm bảng dưới đây ghi các thay đổi đã áp dụng vào code và tài liệu.

| # | Vai trò | Trạng thái | Thay đổi đã áp dụng |
|---|---|---|---|
| 1 | Research Engineer, Pretraining ([en](01-pretraining-research.md), [vi](01-pretraining-research.vi.md)) | Applied (code + docs); GPU runs pending | F1 pretrain code + CPU smoke test; F2 pre-registered G3 protocol + `scaling/fit.py`; F3/§5 normalisation, MinHash dedup, data card; F4 attention-inclusive FLOPs, Track A budget → 101 h; F5 contamination check; F6 grader (vi answers, order, nested braces); F7 chat-template renderer, sampling, stop at `</tool_call>`; F8 8139881 illustrative only; F9 syllables + bytes/token; F10 superseded-decision notices; F11 Track B CPT recipe; F12 CI runs torch smoke test + vi eval. Not yet: LID/heuristic/PII filters, tokenizer training, GitHub issues per F-number |
