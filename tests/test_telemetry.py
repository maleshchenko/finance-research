from types import SimpleNamespace

from fastapi import FastAPI

from app import telemetry


def test_telemetry_is_disabled_by_default(monkeypatch):
    monkeypatch.setattr(telemetry.settings, "otel_enabled", False)

    assert telemetry.configure_telemetry(FastAPI(), SimpleNamespace()) is None


def test_configure_and_shutdown_otel_instrumentation(monkeypatch):
    calls = []

    class _Provider:
        def __init__(self, *, resource):
            self.resource = resource

        def add_span_processor(self, processor):
            calls.append(("add_span_processor", processor))

        def force_flush(self, *, timeout_millis):
            calls.append(("force_flush", timeout_millis))

        def shutdown(self):
            calls.append(("provider_shutdown",))

    class _SqlAlchemyInstrumentor:
        def instrument(self, **kwargs):
            calls.append(("sqlalchemy_instrument", kwargs))

        def uninstrument(self):
            calls.append(("sqlalchemy_uninstrument",))

    class _HttpxInstrumentor:
        def instrument(self, **kwargs):
            calls.append(("httpx_instrument", kwargs))

        def uninstrument(self):
            calls.append(("httpx_uninstrument",))

    app = FastAPI()
    engine = SimpleNamespace(sync_engine=object())
    monkeypatch.setattr(telemetry.settings, "otel_enabled", True)
    monkeypatch.setattr(telemetry, "TracerProvider", _Provider)
    monkeypatch.setattr(telemetry, "OTLPSpanExporter", lambda: "otlp-exporter")
    monkeypatch.setattr(telemetry, "BatchSpanProcessor", lambda exporter: ("batch", exporter))
    monkeypatch.setattr(telemetry.trace, "set_tracer_provider", lambda _provider: None)
    monkeypatch.setattr(
        telemetry.FastAPIInstrumentor,
        "instrument_app",
        lambda instrumented_app, **kwargs: calls.append(
            ("fastapi_instrument", instrumented_app, kwargs)
        ),
    )
    monkeypatch.setattr(
        telemetry.FastAPIInstrumentor,
        "uninstrument_app",
        lambda instrumented_app: calls.append(("fastapi_uninstrument", instrumented_app)),
    )
    monkeypatch.setattr(telemetry, "SQLAlchemyInstrumentor", _SqlAlchemyInstrumentor)
    monkeypatch.setattr(telemetry, "HTTPXClientInstrumentor", _HttpxInstrumentor)

    provider = telemetry.configure_telemetry(app, engine)
    telemetry.shutdown_telemetry(app, provider)

    assert provider.resource.attributes["service.name"] == "finance-research-api"
    assert ("fastapi_instrument", app, {"tracer_provider": provider}) in calls
    sql_call = next(call for call in calls if call[0] == "sqlalchemy_instrument")
    assert sql_call[1]["engine"] is engine.sync_engine
    assert sql_call[1]["enable_commenter"] is False
    assert any(call[0] == "httpx_instrument" for call in calls)
    assert ("force_flush", 5000) in calls
    assert ("provider_shutdown",) in calls
