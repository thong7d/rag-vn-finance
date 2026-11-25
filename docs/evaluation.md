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

## Shared retrieval runner

`rag_release.eval_runner.evaluate_retrieval` takes a verified serving `ReleaseRetriever`,
an explicit list of QA mappings containing qa_id/question/qrels, an owned `run_sync` bridge
and a required max_cases invocation budget. It prevalidates all cases before retrieval.
The initial variant is explicitly `single_query`: each question is passed unchanged as
the single query to the same `ReleaseRetriever.retrieve` used by serving. This evaluates
shared retrieval/reranking, not decomposition, answer generation or judge quality.

Reports bind release ID, ordered input hash and manifest final_k, and contain QA IDs,
ordered chunk/document IDs, metrics and degradation outcomes. They omit questions, source
texts, answers and raw exception messages. A retrieval failure produces evaluation_error;
any such failure suppresses aggregate metrics instead of averaging successful cases only.
Degraded cases retain measured retrieval metrics but cannot be marked gate_eligible.
That field means a complete nondegraded retrieval report, not a passed promotion threshold.
Cancellation propagates to the resource-owning caller.

max_cases bounds retrieval invocations, not token/cost spend, provider attempts or elapsed
time. The caller must supply provider budget/deadline/resource policies before an online run.
Persistent resume, CLI artifact publication, fixed-canary/generation/judge runners, confidence
intervals and quality thresholds remain open. Fixture-based serving parity tests are not an
actual 138-QA baseline or holdout result.

`rag_release.eval_artifact.evaluate_to_directory` publishes the final report and a receipt
as one immutable directory through the shared pipeline publication helper. Files are flushed
and fsynced before rename. The receipt records report SHA256, release/input identity,
publication implementation hash, counts and completeness. Failed evaluations are preserved
as incomplete artifacts with explicit errors, not promoted into successful quality scores.
Cancellation or write/publication failure removes the private staging directory.

An existing output path is refused before retrieval, even for identical inputs. This API
does not load/reuse a prior report or resume work. Preflight is not a path reservation:
simultaneous callers may each perform retrieval under their own invocation budget. For
cooperating publishers, identical complete artifacts reuse the winning directory; different
artifacts are refused and leave the winner unchanged. The shared rename helper can replace
an empty directory created concurrently on POSIX; callers must own the output namespace.
It does not protect against arbitrary external filesystem mutation or guarantee power-loss
durability of the parent directory. Use a fresh private output path for each intended run.

`read_evaluation_artifact` requires an independently trusted report SHA256 plus expected
release, ordered-input and evaluator-implementation hashes. Keep that digest outside the
artifact directory; reading it back from the adjacent receipt does not establish trust.
The reader hashes exact report bytes before parsing, requires canonical JSON, checks run
bindings and receipt counters, and returns a content-free in-memory snapshot without
retrieval. Degraded/incomplete statuses remain unchanged. Report reads are bounded to
64 MiB and receipt reads to 8 KiB; the writer also refuses reports over the read bound.
Direct directory/file symlinks are refused; the caller still owns the parent namespace.

This checks byte identity and bindings, not signatures, semantic truth or an independently
recomputed full report schema. The trusted digest must refer to output from the pinned
evaluator. Publication implementation metadata in the adjacent receipt is syntactically
validated, not independently authenticated by the report digest. This API does not resume
partial work, retry errors or authorize using a report as a quality gate.
