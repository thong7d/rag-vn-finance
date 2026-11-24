"""The release encoder must refuse identity drift and invalid or replayed vectors."""
from types import SimpleNamespace

import numpy as np
import pytest

from rag_release.encoder_gateway import EncoderContract, PassageCanary, VerifiedQueryEncoder
from rag_release.manifest import ReleaseManifest, canonical_hash
from tests.unit.test_release_manifest import payload


@pytest.fixture
def gateway_case():
    manifest = ReleaseManifest.create(**payload())
    contract = EncoderContract.for_release(
        manifest, implementation_sha256="6" * 64, dependency_lock_sha256="7" * 64,
    )
    first, second = np.eye(2, manifest.embedding.dimensions, dtype=np.float32)
    canaries = (
        PassageCanary(text="First source passage", vector=tuple(first.tolist())),
        PassageCanary(text="Second source passage", vector=tuple(second.tolist())),
    )

    class Client:
        metadata = contract.model_dump(mode="json")
        response_contract = contract.model_dump(mode="json")
        mode = "valid"
        cancelled = 0
        calls = []
        def submit(self, *, api_name, **kwargs):
            self.calls.append((api_name, kwargs))
            def result(*, timeout):
                assert 0 < timeout <= 15
                if self.mode == "timeout":
                    raise TimeoutError("fixture")
                if api_name == "/metadata":
                    return self.metadata
                vector = second if kwargs["text"] == canaries[1].text else first
                if self.mode == "wrong_canary":
                    vector = second
                values = vector.tolist()
                if self.mode == "zero":
                    values = [0.0] * len(values)
                if self.mode == "unnormalized":
                    values[0] *= 2
                if self.mode == "short":
                    values = values[:-1]
                if self.mode == "nan":
                    values[0] = float("nan")
                if self.mode == "boolean":
                    values[0] = True
                return {
                    "contract": self.response_contract,
                    "input_sha256": (
                        "0" * 64 if self.mode == "replay"
                        else canonical_hash({"kind": kwargs["kind"], "text": kwargs["text"]})
                    ),
                    "vector": values,
                }
            return SimpleNamespace(
                result=result, cancel=lambda: setattr(self, "cancelled", self.cancelled + 1),
            )
    client = Client()
    client.calls = []
    def create(**kwargs):
        return VerifiedQueryEncoder(
            client, manifest=manifest, contract=contract, canaries=canaries, **kwargs,
        )
    return SimpleNamespace(
        manifest=manifest, contract=contract, canaries=canaries, client=client, create=create,
    )


def test_handshake_and_two_distinct_passage_canaries_precede_query_use(gateway_case):
    case = gateway_case
    encoder = case.create()
    assert [name for name, _ in case.client.calls] == [
        "/metadata", "/encode_pinned", "/encode_pinned",
    ]
    assert all(kwargs["kind"] == "passage" for _, kwargs in case.client.calls[1:])
    query = "passage: this is still a user question"
    vector = encoder(query, spec=case.manifest.embedding)
    assert vector.shape == (1024,) and vector.dtype == np.float32
    assert case.client.calls[-1][1] == {"text": query, "kind": "query"}
    assert not vector.flags.writeable
    with pytest.raises(ValueError):
        vector.setflags(write=True)
    with pytest.raises((AttributeError, TypeError)):
        encoder.contract = None


@pytest.mark.parametrize("field,value", [
    ("revision", "9" * 40), ("tokenizer_revision", "9" * 40),
    ("normalized", False), ("dtype", "float16"), ("pooling", "cls"),
    ("dimensions", 768), ("max_length", 256), ("query_prefix", "wrong: "),
    ("implementation_sha256", "8" * 64), ("dependency_lock_sha256", "8" * 64),
    ("extra", "unknown"),
])
def test_wrong_or_unknown_metadata_refuses_startup_without_canary_calls(gateway_case, field, value):
    case = gateway_case
    case.client.metadata = {**case.client.metadata, field: value}
    with pytest.raises(ValueError):
        case.create()
    assert len(case.client.calls) == 1


def test_declared_contract_must_match_manifest_before_remote_io(gateway_case):
    case = gateway_case
    changed = case.contract.model_copy(update={"max_length": 256})
    with pytest.raises(ValueError):
        VerifiedQueryEncoder(
            case.client, manifest=case.manifest, contract=changed, canaries=case.canaries,
        )
    assert case.client.calls == []


def test_correct_metadata_cannot_hide_wrong_weights_or_pooling(gateway_case):
    case = gateway_case
    case.client.mode = "wrong_canary"
    with pytest.raises(ValueError, match="canary"):
        case.create()


@pytest.mark.parametrize("mode", ["zero", "unnormalized", "short", "nan", "boolean", "replay"])
def test_each_query_response_is_validated_after_successful_startup(gateway_case, mode):
    case = gateway_case
    encoder = case.create()
    case.client.mode = mode
    with pytest.raises(ValueError):
        encoder("question", spec=case.manifest.embedding)


def test_response_contract_drift_is_refused_even_for_unit_vectors(gateway_case):
    case = gateway_case
    encoder = case.create()
    case.client.response_contract = {**case.client.response_contract, "revision": "a" * 40}
    with pytest.raises(ValueError):
        encoder("question", spec=case.manifest.embedding)


@pytest.mark.parametrize("phase", ["startup", "query"])
def test_timed_out_jobs_are_cancelled_and_never_retried(gateway_case, phase):
    case = gateway_case
    encoder = case.create() if phase == "query" else None
    before = len(case.client.calls)
    case.client.mode = "timeout"
    with pytest.raises(TimeoutError):
        (encoder("question", spec=case.manifest.embedding) if encoder else case.create())
    assert case.client.cancelled == 1 and len(case.client.calls) == before + 1


@pytest.mark.parametrize("question", ["", " ", "a" * 4001, None])
def test_invalid_query_does_not_consume_remote_quota(gateway_case, question):
    case = gateway_case
    encoder = case.create()
    count = len(case.client.calls)
    with pytest.raises(ValueError):
        encoder(question, spec=case.manifest.embedding)
    assert len(case.client.calls) == count


def test_manifest_switch_cannot_change_encoder_spec(gateway_case):
    case = gateway_case
    encoder = case.create()
    spec = case.manifest.embedding.model_copy(update={"revision": "9" * 40})
    count = len(case.client.calls)
    with pytest.raises(ValueError):
        encoder("question", spec=spec)
    assert len(case.client.calls) == count


@pytest.mark.parametrize("kind", ["one", "duplicate", "zero", "short"])
def test_startup_requires_valid_distinct_reference_vectors(gateway_case, kind):
    case = gateway_case
    canaries = case.canaries
    if kind == "one":
        canaries = canaries[:1]
    if kind == "duplicate":
        canaries = (canaries[0], canaries[0])
    if kind == "zero":
        canaries = (
            PassageCanary(text=canaries[0].text, vector=(0.0,) * 1024), canaries[1],
        )
    if kind == "short":
        canaries = (
            PassageCanary(text=canaries[0].text, vector=canaries[0].vector[:-1]), canaries[1],
        )
    with pytest.raises(ValueError):
        VerifiedQueryEncoder(
            case.client, manifest=case.manifest, contract=case.contract, canaries=canaries,
        )
    assert case.client.calls == []


def test_startup_cannot_weaken_precision_acceptance_or_timeout(gateway_case):
    case = gateway_case
    for seconds in [0, -1, 16, float("nan"), True]:
        with pytest.raises(ValueError):
            case.create(timeout_seconds=seconds)
    assert case.client.calls == []




@pytest.mark.parametrize("field,value", [("schema_version", True), ("normalized", 1)])
@pytest.mark.parametrize("phase", ["startup", "response"])
def test_literal_numeric_boolean_substitutions_cannot_pass_exact_contract(gateway_case, field, value, phase):
    case = gateway_case
    if phase == "startup":
        case.client.metadata = {**case.client.metadata, field: value}
        with pytest.raises(ValueError):
            case.create()
    else:
        encoder = case.create()
        case.client.response_contract = {**case.client.response_contract, field: value}
        with pytest.raises(ValueError):
            encoder("question", spec=case.manifest.embedding)


def test_cosine_uses_actual_norms_for_identical_vectors_within_unit_tolerance(gateway_case):
    case = gateway_case
    references = []
    for canary in case.canaries:
        values = tuple(component * 0.999994 for component in canary.vector)
        references.append(PassageCanary(text=canary.text, vector=values))
    original_submit = case.client.submit
    def submit(**kwargs):
        job = original_submit(**kwargs)
        original_result = job.result
        def result(**options):
            raw = original_result(**options)
            if kwargs["api_name"] != "/metadata":
                raw["vector"] = [value * 0.999994 for value in raw["vector"]]
            return raw
        job.result = result
        return job
    case.client.submit = submit
    VerifiedQueryEncoder(
        case.client, manifest=case.manifest, contract=case.contract, canaries=tuple(references),
    )


def test_startup_checkpoint_stops_before_canaries_when_cancelled_after_metadata(gateway_case):
    case = gateway_case
    def checkpoint():
        if case.client.calls:
            raise InterruptedError("fixture startup cancelled")
    with pytest.raises(InterruptedError):
        case.create(startup_check=checkpoint)
    assert [name for name,_ in case.client.calls] == ["/metadata"]


def test_startup_checkpoint_is_not_retained_as_a_query_deadline(gateway_case):
    case = gateway_case
    expired = False
    def checkpoint():
        if expired:
            raise InterruptedError("expired startup")
    encoder = case.create(startup_check=checkpoint)
    expired = True
    assert encoder("query after startup", spec=case.manifest.embedding).shape == (1024,)


def test_fp32_rounding_within_fixed_canary_tolerance_is_accepted(gateway_case):
    case = gateway_case
    references = list(case.canaries)
    values = list(references[0].vector)
    values[1] = 2e-7
    references[0] = PassageCanary(text=references[0].text, vector=tuple(values))
    VerifiedQueryEncoder(
        case.client, manifest=case.manifest, contract=case.contract, canaries=tuple(references),
    )
