# Versioned evaluation protocol

On 2026-11-16 the user confirmed the original 2015–2024 corpus scope. The original 150-row
QA file is preserved (SHA256
`6533b2fbebdf4ea9b4110fb42300bb32fb619697b6f0980e2a9620dfcbe9895f`).
Twelve QA from eleven source articles published in 2025 are retained in an explicit excluded
partition, rather than evaluated against an index that lacks their evidence.

Generate the immutable split with:

```text
python -m rag_release eval-split --qa pipeline/synthetic_qa/ground_truth_final.jsonl --source pipeline/data/processed/cleaned.parquet --corpus .artifacts/data/validation-2015-2024-01/documents.jsonl --output .artifacts/evaluation/split-2015-2024-v1
```

The fixed seed is `finance-news-eval-v1`; 70% of source-document groups, rounded down,
are assigned to tuning. Assignment sorts SHA256(seed, doc_id) values; input row order has
no effect. All questions from a source article stay together. Duplicate normalized questions
are rejected, including duplicates assigned to different articles.

The current split contains 94 tuning QA from 88 articles and 44 holdout QA from 38 articles.
There are no shared source articles. All 126 source articles remain in the full 9,322-document
candidate corpus and the built SQLite index. Splitting the evaluation dataset never removes
articles from retrieval. Five fixed tuning QA form the canary; holdout answers are reserved
for final evaluation. A versioned report binds inputs, partition hashes, scope, seed and code.

Retrieval evaluation uses explicit document qrels, obtained from source metadata rather than
a chunk-ID prefix. Current generated QA have one binary source-document qrel each. These are
weak source labels; they do not imply every chunk of that article contains the exact answer.
The additional human-reviewed evidence cases remain E3.

Hit@5 and MRR@5 measure relevant source coverage in the first five returned **chunk slots**.
Repeated chunks retain their original positions; they cannot pull a sixth result into the
cutoff. nDCG@5 gives a document's gain only on its first occurrence and computes the ideal
ranking from all relevant qrels, including those never retrieved. Graded gain is
`2^relevance - 1`, discounted by `log2(rank + 1)`. Recall counts unique relevant documents.
No positive qrels is an explicit unscorable/error condition; abstention cases need their
own E3/E4 measure, rather than an invented retrieval score.

The legacy evaluator inferred relevance from chunk-ID prefixes and normalized nDCG by the
hits it had retrieved. Its scores are not a production baseline for this protocol.
Reproducing serving behavior and the dense/sparse/hybrid/rerank/decomposition ablations
remains E1/E5. AIO and RAGAS, judge errors, confidence intervals and promotion gates remain E4.
No model-quality result is claimed by the split or metric unit tests.
