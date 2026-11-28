"""Instance-bound TemporalRuntime dependency injection and boundary error sanitization."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict, replace
from datetime import timedelta
from uuid import uuid4

import pytest
from temporalio import activity, workflow
from temporalio.exceptions import ApplicationError
from temporalio.exceptions import CancelledError as TemporalCancelledError
from temporalio.testing import ActivityEnvironment, WorkflowEnvironment
from temporalio.worker import Replayer, Worker

with workflow.unsafe.imports_passed_through():
    from pydantic import BaseModel
    from pydantic_ai.durable_exec.temporal import PydanticAIPlugin
    from pydantic_ai.exceptions import ModelHTTPError
    from temporalio.client import WorkflowFailureError
    from tests.support import Scripted, tool_result
    from tests.test_temporal_runtime import sandbox_runner, server_options

    from forkreduce import ForkReduceError, build
    from forkreduce.contrib import temporal as adapter
    from forkreduce.contrib.temporal import (
        FAILURE_TYPES,
        MAP_QUERIES_WORKFLOW_NAME,
        QUERY_BATCH_WORKFLOW_NAME,
        RUN_QUERY_ACTIVITY_NAME,
        InMemoryMessageStore,
        MapQueriesInput,
        QueryActivityInput,
        QueryActivityOutput,
        TemporalRuntime,
        create_temporal_activities,
        freeze_prefix,
        query_activity_input,
        sanitize_query_activity_error,
        set_redact_error_details,
    )
    from forkreduce.policy import Policy


class ScopedAnswer(BaseModel):
    text: str


def test_public_temporal_name_and_failure_constants() -> None:
    assert RUN_QUERY_ACTIVITY_NAME == "forkreduce.run_query"
    assert MAP_QUERIES_WORKFLOW_NAME == "forkreduce.map_queries"
    assert QUERY_BATCH_WORKFLOW_NAME == "forkreduce.query_batch"
    expected = {
        "validation",
        "transport",
        "permanent",
        "budget",
        "session_factory_missing",
        "ref_namespace_mismatch",
    }
    assert expected == FAILURE_TYPES
    names = adapter.forkreduce_temporal_names()
    assert names.activity_name == RUN_QUERY_ACTIVITY_NAME
    assert names.map_workflow_name == MAP_QUERIES_WORKFLOW_NAME
    assert names.batch_workflow_name == QUERY_BATCH_WORKFLOW_NAME


def test_temporal_runtime_validates_init_and_registration_arguments() -> None:
    session = build(
        Scripted(lambda _m, info, _n: tool_result(info, "ScopedAnswer", {"text": "ok"})).model(),
        documents="Synthetic validation document.",
        instructions="Answer.",
        outputs=[ScopedAnswer],
        warmup=False,
    )
    with pytest.raises(ValueError, match="only one of session_factory"):
        TemporalRuntime(
            session_factory=lambda _f: session,
            default_session_factory=lambda _f: session,
        )
    with pytest.raises(TypeError, match="redact_error_details"):
        TemporalRuntime(redact_error_details="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="match session.prefix_hash"):
        TemporalRuntime(sessions={"wrong-hash": session})

    runtime = TemporalRuntime(sessions=[session], prefix="app.", redact_error_details=True)
    assert not hasattr(runtime, "names")
    assert runtime.prefix == "app."
    assert runtime.activity_name == "app." + RUN_QUERY_ACTIVITY_NAME
    assert runtime.map_workflow_name == "app." + MAP_QUERIES_WORKFLOW_NAME
    assert runtime.batch_workflow_name == "app." + QUERY_BATCH_WORKFLOW_NAME
    assert runtime.redact_error_details is True
    runtime.set_redact_error_details(False)
    assert runtime.redact_error_details is False
    with pytest.raises(TypeError, match="redact_error_details"):
        runtime.set_redact_error_details(1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="redact_error_details"):
        set_redact_error_details(1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("failure_type", "non_retryable"),
    [
        ("transport", False),
        ("validation", False),
        ("permanent", True),
        ("budget", True),
        ("session_factory_missing", False),
        ("ref_namespace_mismatch", True),
    ],
)
def test_sanitize_query_activity_error_preserves_safe_metadata_and_strips_sensitive_fields(
    failure_type: str,
    non_retryable: bool,
) -> None:
    marker = f"synthetic-sensitive-{failure_type}-payload"
    original = ApplicationError(
        marker,
        failure_type,
        {
            "forkreduce_attempt": 2,
            "feedback_retries_used": 3,
            "ignored": marker,
            "nested": {"marker": marker},
        },
        type=failure_type,
        non_retryable=non_retryable,
        next_retry_delay=timedelta(seconds=7),
    )
    original.__cause__ = RuntimeError(marker)
    safe = sanitize_query_activity_error(original, query_id="q-safe")
    assert safe.type == failure_type
    assert safe.non_retryable is non_retryable
    assert safe.next_retry_delay == timedelta(seconds=7)
    assert safe.details == (
        failure_type,
        {
            "forkreduce_attempt": 2,
            "attempt": 2,
            "retryable": not non_retryable,
            "query_id": "q-safe",
            "feedback_retries_used": 3,
        },
    )
    assert marker not in safe.message
    assert marker not in repr(safe.details)
    assert safe.__cause__ is None
    assert safe.__context__ is None


def test_sanitize_query_activity_error_filters_untrusted_application_error_fields() -> None:
    marker = "synthetic-untrusted-application-error-marker"
    original = ApplicationError(
        marker,
        "transport",
        {
            "forkreduce_attempt": 4,
            "feedback_retries_used": True,
            "negative": -1,
            "ignored": marker,
            "nested": {"forkreduce_attempt": 99},
        },
        marker,
        type=f"untrusted-{marker}",
        non_retryable=True,
        next_retry_delay=timedelta(seconds=-1),
    )
    safe = sanitize_query_activity_error(original, query_id="q-untrusted")
    assert safe.type == "unexpected"
    assert safe.non_retryable is True
    assert safe.next_retry_delay is None
    assert safe.details == (
        {
            "forkreduce_attempt": 4,
            "attempt": 4,
            "retryable": False,
            "query_id": "q-untrusted",
        },
    )
    assert marker not in safe.message
    assert marker not in repr(safe.details)
    assert safe.__cause__ is None
    assert safe.__context__ is None


@pytest.mark.parametrize("link", ["__cause__", "__context__"])
async def test_redacted_activity_handles_unprintable_and_cyclic_exceptions_without_stringifying(
    link: str,
) -> None:
    marker = f"synthetic-unprintable-marker-{link}"

    class UnprintableStoreError(Exception):
        def __str__(self) -> str:
            raise AssertionError("exception stringification must not run")

    class FailingStore(InMemoryMessageStore):
        async def get(self, ref: str) -> bytes:
            err = UnprintableStoreError(marker)
            setattr(err, link, err)
            raise err

    runtime = TemporalRuntime(prefix_store=FailingStore(), redact_error_details=True)
    payload = QueryActivityInput(
        prefix_hash="synthetic-hash",
        query_id="q-unprintable",
        tail="Question",
        output_name="ScopedAnswer",
        prefix_ref="ref-1",
    )
    env = ActivityEnvironment()
    env.info = replace(env.info, attempt=2)
    with pytest.raises(ApplicationError) as caught:
        await env.run(runtime.execute_query_activity, payload)

    safe = caught.value
    assert safe.type == "unexpected"
    assert safe.non_retryable is False
    assert safe.next_retry_delay is None
    assert safe.details == (
        {
            "forkreduce_attempt": 2,
            "attempt": 2,
            "retryable": True,
            "query_id": "q-unprintable",
        },
    )
    assert marker not in safe.message
    assert marker not in repr(safe.details)
    assert safe.__cause__ is None
    assert safe.__context__ is None


async def test_redacted_activity_sanitizes_unprintable_value_and_forkreduce_errors() -> None:
    class UnprintableValueError(ValueError):
        def __str__(self) -> str:
            raise AssertionError("ValueError stringification must not run")

    class UnprintableForkReduceError(ForkReduceError):
        def __str__(self) -> str:
            raise AssertionError("ForkReduceError stringification must not run")

    store = InMemoryMessageStore()
    session = build(
        Scripted(lambda _m, info, _n: tool_result(info, "ScopedAnswer", {"text": "ok"})).model(),
        documents="Synthetic doc.",
        instructions="Answer.",
        outputs=[ScopedAnswer],
        warmup=False,
    )
    prefix_ref = await freeze_prefix(session, store)

    def bad_factory(_frozen: adapter.FrozenPrefix) -> adapter.Session:
        raise UnprintableValueError("sensitive")

    runtime = TemporalRuntime(
        prefix_store=store,
        message_store=store,
        session_factory=bad_factory,
        redact_error_details=True,
    )
    query = query_activity_input(
        session, query_id="q-factory", tail="Question", output_name="ScopedAnswer", prefix_ref=prefix_ref
    )
    with pytest.raises(ApplicationError) as caught:
        await ActivityEnvironment().run(runtime.execute_query_activity, query)
    assert caught.value.type == "permanent"
    assert caught.value.non_retryable is True
    assert caught.value.__cause__ is None and caught.value.__context__ is None

    def raise_forkreduce(_m, _info, _n):  # type: ignore[no-untyped-def]
        raise UnprintableForkReduceError("sensitive")

    failing_session = build(
        Scripted(raise_forkreduce).model(),
        documents="Synthetic doc.",
        instructions="Answer.",
        outputs=[ScopedAnswer],
        warmup=False,
    )
    runtime2 = TemporalRuntime(sessions=[failing_session], redact_error_details=True)
    query2 = query_activity_input(failing_session, query_id="q-fr-err", tail="Question", output_name="ScopedAnswer")
    with pytest.raises(ApplicationError) as caught2:
        await ActivityEnvironment().run(runtime2.execute_query_activity, query2)
    assert caught2.value.type == "permanent"
    assert caught2.value.non_retryable is True
    assert caught2.value.__cause__ is None and caught2.value.__context__ is None


@pytest.mark.parametrize(
    "control_error",
    [
        asyncio.CancelledError("synthetic-cancel"),
        TemporalCancelledError("synthetic-temporal-cancel"),
        KeyboardInterrupt(),
        SystemExit(19),
    ],
)
async def test_redacted_activity_propagates_cancellation_and_process_control(
    control_error: BaseException,
) -> None:
    class RaisingStore(InMemoryMessageStore):
        async def get(self, ref: str) -> bytes:
            raise control_error

    runtime = TemporalRuntime(prefix_store=RaisingStore(), redact_error_details=True)
    payload = QueryActivityInput(
        prefix_hash="synthetic-hash",
        query_id="q-control",
        tail="Question",
        output_name="ScopedAnswer",
        prefix_ref="ref-control",
    )
    with pytest.raises(type(control_error)) as caught:
        await runtime.execute_query_activity(payload)
    assert caught.value is control_error


@pytest.mark.parametrize("plugin", [False, True])
async def test_two_isolated_temporal_runtimes_run_concurrently_without_globals(
    caplog: pytest.LogCaptureFixture,
    plugin: bool,
) -> None:
    # Ensure module-level singletons remain completely unset throughout execution.
    assert adapter._PREFIX_STORE is None
    assert adapter._STORE is None
    assert adapter._DEFAULT_FACTORY is None

    marker = "synthetic-sensitive-provider-secret-9981"

    def make_tenant_bundle(label: str) -> tuple[adapter.Session, InMemoryMessageStore, TemporalRuntime]:
        def handler(_messages, info, _n):  # type: ignore[no-untyped-def]
            qid = activity.info().activity_id.rsplit(":", 1)[1]
            if qid == "fail":
                raise ModelHTTPError(502, marker, body={"raw": marker})
            return tool_result(info, "ScopedAnswer", {"text": f"{label}:{qid}"})

        model = Scripted(handler).model()
        sess = build(
            model,
            documents=f"Synthetic isolated document for {label}.",
            instructions="Answer accurately.",
            outputs=[ScopedAnswer],
            warmup=False,
            policy=Policy(retries=1, retry_backoff=0.001, max_backoff=0.001),
        )
        store = InMemoryMessageStore()

        def restore(frozen: adapter.FrozenPrefix) -> adapter.Session:
            return build(
                model,
                documents=frozen.documents,
                instructions=frozen.instructions,
                outputs=[ScopedAnswer],
                output_mode=frozen.output_mode,
                warmup=False,
                policy=Policy(retries=1, retry_backoff=0.001, max_backoff=0.001),
            )

        rt = TemporalRuntime(
            prefix_store=store,
            message_store=store,
            session_factory=restore,
            prefix="" if label == "alpha" else "beta:",
            redact_error_details=True,
        )
        return sess, store, rt

    sess_a, store_a, rt_a = make_tenant_bundle("alpha")
    sess_b, store_b, rt_b = make_tenant_bundle("beta")
    ref_a = await freeze_prefix(sess_a, store_a)
    ref_b = await freeze_prefix(sess_b, store_b)

    # Also verify create_temporal_activities factory helper constructs equivalent bound callables.
    helper_activities = create_temporal_activities(
        prefix_store=store_b,
        message_store=store_b,
        default_session_factory=rt_b.default_session_factory,
        prefix="beta:",
        redact_error_details=True,
    )
    assert len(helper_activities) == 1

    plugins = [PydanticAIPlugin()] if plugin else []
    runner = sandbox_runner()
    caplog.set_level(logging.WARNING, logger="temporalio.activity")

    async with await WorkflowEnvironment.start_time_skipping(plugins=plugins, **server_options()) as env:
        queue_a = f"isolated-alpha-{uuid4()}"
        queue_b = f"isolated-beta-{uuid4()}"
        async with (
            Worker(
                env.client,
                task_queue=queue_a,
                workflows=list(rt_a.workflows),
                activities=list(rt_a.activities),
                workflow_runner=runner,
            ),
            Worker(
                env.client,
                task_queue=queue_b,
                workflows=list(rt_b.workflows),
                activities=list(helper_activities),
                workflow_runner=runner,
            ),
        ):
            handle_a = await env.client.start_workflow(
                rt_a.map_workflow_name,
                MapQueriesInput(
                    queries=[
                        query_activity_input(
                            sess_a, query_id="q1", tail="First", output_name="ScopedAnswer", prefix_ref=ref_a
                        ),
                        query_activity_input(
                            sess_a, query_id="fail", tail="Fail", output_name="ScopedAnswer", prefix_ref=ref_a
                        ),
                    ],
                    batch_size=2,
                    on_query_failure="return",
                ),
                result_type=list[QueryActivityOutput],
                id=f"isolated-run-a-{uuid4()}",
                task_queue=queue_a,
                execution_timeout=timedelta(seconds=30),
            )
            handle_b = await env.client.start_workflow(
                rt_b.map_workflow_name,
                MapQueriesInput(
                    queries=[
                        query_activity_input(
                            sess_b, query_id="q1", tail="First", output_name="ScopedAnswer", prefix_ref=ref_b
                        ),
                    ],
                    batch_size=1,
                ),
                result_type=list[QueryActivityOutput],
                id=f"isolated-run-b-{uuid4()}",
                task_queue=queue_b,
                execution_timeout=timedelta(seconds=30),
            )
            with env.auto_time_skipping_disabled():
                results_a, results_b = await asyncio.gather(
                    asyncio.wait_for(handle_a.result(), 30),
                    asyncio.wait_for(handle_b.result(), 30),
                )

            assert results_a[0].output_ref is not None
            assert json.loads(await store_a.get(results_a[0].output_ref)) == {"text": "alpha:q1"}
            assert results_a[1].failure_kind == "retryable_exhausted"
            assert results_a[1].failure_type == "transport"
            assert results_a[1].attempts == 2
            assert marker not in json.dumps([asdict(r) for r in results_a])

            assert results_b[0].output_ref is not None
            assert json.loads(await store_b.get(results_b[0].output_ref)) == {"text": "beta:q1"}
            # Stores never leaked cross-runtime blobs.
            assert results_b[0].output_ref not in store_a._data
            assert results_a[0].output_ref not in store_b._data

            # Raise mode on redacted runtime never leaks marker into WorkflowFailureError or history.
            with pytest.raises(WorkflowFailureError) as fail_info:
                await env.client.execute_workflow(
                    rt_a.map_workflow_name,
                    MapQueriesInput(
                        queries=[
                            query_activity_input(
                                sess_a, query_id="fail", tail="Raise", output_name="ScopedAnswer", prefix_ref=ref_a
                            )
                        ],
                        on_query_failure="raise",
                    ),
                    result_type=list[QueryActivityOutput],
                    id=f"isolated-raise-a-{uuid4()}",
                    task_queue=queue_a,
                    execution_timeout=timedelta(seconds=30),
                )
            assert marker not in str(fail_info.value)

            hist_a = await handle_a.fetch_history()
            hist_b = await handle_b.fetch_history()
            assert marker not in hist_a.to_json()
            assert marker not in caplog.text

        await Replayer(workflows=list(rt_a.workflows), plugins=plugins, workflow_runner=runner).replay_workflow(hist_a)
        await Replayer(workflows=list(rt_b.workflows), plugins=plugins, workflow_runner=runner).replay_workflow(hist_b)

    assert adapter._PREFIX_STORE is None
    assert adapter._STORE is None
    assert adapter._DEFAULT_FACTORY is None
