# Module 1 — Rule Ingestion (NoSentence Branch)

## Status
🔄 REFACTORED — Sentence classifier removed, chunk-level extraction

## What Changed (NoSentence vs main)
1. **Sentence classifier REMOVED** — chunks go directly to LLaMA
2. **Identifier extractor ADDED** — regex extracts PascalCase, SCREAMING_SNAKE, backtick code, numeric values from chunks
3. **LLaMA prompt redesigned** — chunk-level, multi-mechanism extraction, identifiers injected
4. **Dedup/merge ADDED** — normalizes mechanism_name to snake_case, merges duplicates, filters garbage
5. **related_code_hint** now populated from actual identifiers found in the document text

## Pipeline
```
URL → fetcher.py (Docling)
    → chunk_classifier.py (DeBERTa, threshold=0.35)
    → mapper.py (LLaMA 3.1:8b, chunk-level + identifiers)
    → dedup.py (normalize + merge + filter)
    → workspace/{blockchain_name}/docs/{blockchain_name}_mechanisms.json
```

## 실행 방법
```bash
python module1/pipeline.py \
  --url "https://wiki.polkadot.network/..." \
  --ollama-url "https://xxxx.trycloudflare.com" \
  --blockchain-name "polkadot"
```

## 파일 구조
```
module1/
├── pipeline.py                ← 단일 진입점 (sentence classifier 호출 없음)
├── fetcher.py                 ← URL → Docling chunks (변경 없음)
├── chunk_classifier.py        ← DeBERTa chunk-level 필터 (변경 없음)
├── identifier_extractor.py    ← [NEW] chunk에서 코드 식별자/숫자 추출
├── mapper.py                  ← [REDESIGNED] chunk 단위 multi-mechanism 추출
├── dedup.py                   ← [NEW] mechanism 정규화/병합/필터
├── sentence_classifier.py     ← [KEPT but UNUSED] — 호환성용 보관
├── prompts/
│   └── mechanism_extraction.txt  ← [REDESIGNED] chunk + identifiers 프롬프트
├── schema/
│   └── mechanism_schema.json     ← 출력 스키마 (변경 없음)
├── my_blockchain_classifier/     ← DeBERTa 모델 (stage1만 사용)
└── training/                     ← 학습 스크립트 (변경 없음)
```

## 핵심 차이: main vs NoSentence
| | main | NoSentence |
|---|---|---|
| Sentence classifier | threshold=0.80 | **REMOVED** |
| LLaMA input | 개별 문장 1개 | chunk 전체 + identifiers |
| LLaMA output | mechanism 1개 | mechanism **여러 개** (JSON array) |
| related_code_hint | LLaMA 추측 (대부분 []) | 문서에서 regex로 추출 |
| mechanism_name | 일관성 없음 | snake_case 정규화 |
| Dedup | 없음 | 자동 병합 |
| Expected output | ~8개 (Polkadot) | **30-50+개** |

## Identifier Extractor Patterns
| Pattern | Example | Purpose |
|---|---|---|
| PascalCase | BondingDuration, MaxNominators | Rust/Go type names |
| SCREAMING_SNAKE | MAX_VALIDATORS, EPOCH_DURATION | Constants |
| Backtick code | \`slash_fraction\`, \`sessions_per_era\` | Inline code refs |
| Numeric + unit | "28 eras", "0.1%", "256 validators" | doc_value candidates |
| Type hints | Perbill, Permill, BlockNumber | Substrate types |
| API paths | /staking/params | On-chain query hints |

## Ollama Setup
Root CLAUDE.md 참조. `--ollama-url` 파라미터로 전달 (하드코딩 금지).
