# SPDX-License-Identifier: Apache-2.0
"""Regression tests for fork commit 046eb29ac.

``register_kv_cache`` / ``unregister_kv_cache`` are declared
``HandlerType.BLOCKING`` with ``requires_client_affinity=True`` -- like
store/retrieve -- so the gRPC dispatcher hands them to the client-identity
affinity pool instead of running them inline in the request loop. A SYNC
registration of a large engine (88 layers per worker) takes minutes; while
it ran inline (pre-fix SERIALIZED under the single serialized handler lock)
the server answered nothing and the remaining workers' connect pings
starved into "Cannot reach the LMCache MP server", killing the engine.

CPU-only: the dispatch test drives ``_GeneratedServicer._dispatch`` with a
mocked affinity pool; no transport, GPU, or server is started.
"""

# Standard
import threading
from unittest.mock import MagicMock

# First Party
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as mod
from lmcache.v1.multiprocess.request_handler import (
    HandlerType,
    get_request_handler_options,
)
from lmcache.v1.multiprocess.transport.grpc_impl.server import _GeneratedServicer
from lmcache.v1.multiprocess.transport.grpc_impl.server_handlers import (
    GrpcRequestHandler,
)
from lmcache.v1.transport.grpc.endpoint import CLIENT_ID_METADATA_KEY

REGISTRATION_HANDLERS = ("register_kv_cache", "unregister_kv_cache")


def _make_servicer(pool: MagicMock) -> _GeneratedServicer:
    """A servicer wired to the given (mock) affinity pool, bypassing gRPC."""
    servicer = _GeneratedServicer.__new__(_GeneratedServicer)
    servicer._affinity_pool = pool
    servicer._affinity_submit_lock = threading.Lock()
    servicer._serialized_handler_lock = threading.Lock()
    servicer._normal_slots = threading.BoundedSemaphore(2)
    return servicer


def _registered(
    handler, handler_type: HandlerType, requires_client_affinity: bool
) -> GrpcRequestHandler:
    return GrpcRequestHandler(
        operation=getattr(handler, "__name__", "register_kv_cache"),
        handler=handler,
        handler_type=handler_type,
        requires_client_affinity=requires_client_affinity,
        request_decoder=lambda request: (7, None, None),
        response_encoder=lambda result: f"encoded:{result}",
    )


class TestRegistrationHandlerDeclarations:
    def test_registration_runs_in_the_affinity_pool(self) -> None:
        """Both registration handlers are BLOCKING + client-affinity.

        The declaration *is* the routing decision: any transport that
        honours these flags (the mq main loop ran SERIALIZED handlers
        inline pre-fix) sends them off the loop.
        """
        for name in REGISTRATION_HANDLERS:
            func = getattr(mod.LMCacheDrivenTransferModule, name)
            options = get_request_handler_options(func)
            assert options is not None, f"{name} lost its request_handler decorator"
            assert options.handler_type is HandlerType.BLOCKING, name
            assert options.requires_client_affinity is True, name

    def test_registration_matches_store_affinity_treatment(self) -> None:
        """Registration is served exactly like store/retrieve (the commit's
        stated intent), on the same client-affinity pool."""
        store_options = get_request_handler_options(
            mod.LMCacheDrivenTransferModule.store
        )
        assert store_options is not None
        assert store_options.handler_type is HandlerType.BLOCKING
        for name in REGISTRATION_HANDLERS:
            options = get_request_handler_options(
                getattr(mod.LMCacheDrivenTransferModule, name)
            )
            assert (
                options.requires_client_affinity
                == store_options.requires_client_affinity
            ), name

    def test_discovery_binds_registration_as_affinity(self, tmp_path) -> None:
        """The real discovery path (``iter_request_handlers`` against a live
        module instance) exports the affinity flags end to end."""
        module = mod.LMCacheDrivenTransferModule(
            MagicMock(), fd_socket_path=str(tmp_path / "fd.sock")
        )
        try:
            from lmcache.v1.multiprocess.request_handler import iter_request_handlers

            bound = {
                registered.operation: registered
                for registered in iter_request_handlers(module)
            }
            for name in REGISTRATION_HANDLERS:
                assert name in bound, f"{name} not discovered as a handler"
                options = bound[name].options
                assert options.handler_type is HandlerType.BLOCKING, name
                assert options.requires_client_affinity is True, name
        finally:
            module.close()


class TestDispatchRoutesRegistrationsToThePool:
    def test_affinity_registration_is_submitted_not_run_inline(self) -> None:
        """A BLOCKING + affinity registration dispatch submits the handler
        to the affinity pool keyed on the client identity and waits on the
        future; the handler body never runs on the calling loop thread.
        """
        executed_on: list[int] = []
        payload_marker = object()

        def register_kv_cache(*args):
            executed_on.append(threading.get_ident())
            return "registered"

        pool = MagicMock()
        future = MagicMock()
        future.result.return_value = "registered"
        pool.submit.return_value = future
        servicer = _make_servicer(pool)

        client_id = "worker-identity-1"
        context = MagicMock()
        context.invocation_metadata.return_value = [(CLIENT_ID_METADATA_KEY, client_id)]

        result = servicer._dispatch(
            _registered(
                register_kv_cache,
                HandlerType.BLOCKING,
                requires_client_affinity=True,
            ),
            payload_marker,
            context,
        )

        pool.submit.assert_called_once()
        submit_args, submit_kwargs = pool.submit.call_args
        assert submit_args[0] is register_kv_cache
        assert submit_args[1:] == (7, None, None)
        assert submit_kwargs == {"affinity_key": hash(client_id)}
        assert future.result.call_count == 1
        assert executed_on == [], "registration ran inline on the event loop"
        assert result == "encoded:registered"

    def test_serialized_registration_would_have_blocked_the_loop(self) -> None:
        """Control for the pre-fix declaration: a SERIALIZED handler runs
        inline on the calling thread and never touches the pool -- which
        is exactly what starved the other workers' pings."""
        executed_on: list[int] = []

        def register_kv_cache(*args):
            executed_on.append(threading.get_ident())
            return "registered"

        pool = MagicMock()
        servicer = _make_servicer(pool)
        context = MagicMock()
        context.invocation_metadata.return_value = []

        result = servicer._dispatch(
            _registered(register_kv_cache, HandlerType.SERIALIZED, False),
            object(),
            context,
        )

        pool.submit.assert_not_called()
        assert executed_on == [threading.get_ident()]
        assert result == "encoded:registered"
