"""Optional OpenTelemetry tracing for the API, database, HTTP clients, and agent graph."""

from __future__ import annotations

import structlog
from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from sqlalchemy.ext.asyncio import AsyncEngine

from app.config import settings

log = structlog.get_logger(__name__)
tracer = trace.get_tracer("finance-research")


def configure_telemetry(app: FastAPI, engine: AsyncEngine) -> TracerProvider | None:
    if not settings.otel_enabled:
        log.info("otel_tracing_disabled")
        return None

    provider = TracerProvider(
        resource=Resource.create({SERVICE_NAME: settings.otel_service_name})
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)

    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)
    SQLAlchemyInstrumentor().instrument(
        engine=engine.sync_engine,
        tracer_provider=provider,
        enable_commenter=False,
    )
    HTTPXClientInstrumentor().instrument(tracer_provider=provider)
    log.info(
        "otel_tracing_enabled",
        service_name=settings.otel_service_name,
        exporter="otlp_http",
    )
    return provider


def shutdown_telemetry(app: FastAPI, provider: TracerProvider | None) -> None:
    if provider is None:
        return

    FastAPIInstrumentor.uninstrument_app(app)
    SQLAlchemyInstrumentor().uninstrument()
    HTTPXClientInstrumentor().uninstrument()
    provider.force_flush(timeout_millis=5000)
    provider.shutdown()
