"""Arize AX tracing (OpenInference over OTLP).

- arize.otel.register() sets a global OTel TracerProvider whose exporter sends spans to
  Arize AX (default https://otlp.arize.com/v1, gRPC) with space_id / api_key headers.
- LangChainInstrumentor traces the RAG chain, retriever, agent executor, tools and the
  LangChain chat model calls (LLM spans with messages + token counts).
- Model.chat() calls the provider SDK directly (basic pipeline + agent tools). Those calls are
  traced with llm_span() below instead of the Bedrock/Anthropic OpenInference instrumentors:
  the instrumentors would also fire *inside* every LangChain LLM call and Arize would then
  count tokens/cost twice.

Settings (env var first, then /etc/secrets/<name>):
  ARIZE_SPACE_ID      / arize-space-id      required
  ARIZE_API_KEY       / arize-api-key       required
  ARIZE_PROJECT_NAME  / arize-project-name  default "travel-advisor"
  ARIZE_COLLECTOR_ENDPOINT (env only)       e.g. https://otlp.eu-west-1a.arize.com/v1
Without space id / api key tracing stays off (no-op tracer) and the app still runs.
"""

import logging
import os
from contextlib import contextmanager
from typing import Iterator, Optional

from opentelemetry import trace
from openinference.instrumentation import (
    get_attributes_from_context,
    get_input_attributes,
    get_llm_attributes,
    get_output_attributes,
    get_span_kind_attributes,
)
from openinference.semconv.trace import OpenInferenceSpanKindValues

from utils.secrets import read_secret

logger = logging.getLogger(__name__)

DEFAULT_PROJECT_NAME = "travel-advisor"


def _setting(env_name: str, secret_name: str, default: str = "") -> str:
    return (os.environ.get(env_name) or read_secret(secret_name) or default).strip()


def init_tracing(service_name: str) -> bool:
    """Register the Arize AX exporter and instrument LangChain. Returns True if tracing is on."""
    space_id = _setting("ARIZE_SPACE_ID", "arize-space-id")
    api_key = _setting("ARIZE_API_KEY", "arize-api-key")
    project_name = _setting(
        "ARIZE_PROJECT_NAME", "arize-project-name", DEFAULT_PROJECT_NAME
    )
    if not space_id or not api_key:
        logger.warning(
            "Arize tracing disabled: ARIZE_SPACE_ID / ARIZE_API_KEY not set"
        )
        return False

    from arize.otel import register
    from openinference.instrumentation.langchain import LangChainInstrumentor

    # service.name ends up next to the k8s.* attributes from OTEL_RESOURCE_ATTRIBUTES
    os.environ.setdefault("OTEL_SERVICE_NAME", service_name)

    tracer_provider = register(
        space_id=space_id,
        api_key=api_key,
        project_name=project_name,
        verbose=False,
    )
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
    logger.info(f"Arize tracing enabled: project={project_name}")
    return True


def span_kind(kind: OpenInferenceSpanKindValues) -> dict:
    return dict(get_span_kind_attributes(kind))


@contextmanager
def llm_span(
    name: str,
    *,
    provider: str,
    system: Optional[str],
    model_name: str,
    prompt: str,
    invocation_parameters: dict,
) -> Iterator["LlmSpan"]:
    """OpenInference LLM span around one direct (non-LangChain) chat call."""
    tracer = trace.get_tracer("travel-advisor.models")
    attributes = {
        **span_kind(OpenInferenceSpanKindValues.LLM),
        # session / metadata / tags set with openinference using_*() context managers
        **dict(get_attributes_from_context()),
        **get_llm_attributes(
            provider=provider,
            system=system,
            model_name=model_name,
            invocation_parameters=invocation_parameters,
            input_messages=[{"role": "user", "content": prompt}],
        ),
        **get_input_attributes(prompt),
    }
    with tracer.start_as_current_span(
        name, context=_langchain_parent_context(), attributes=attributes
    ) as span:
        yield LlmSpan(span)


def _langchain_parent_context():
    """Inside a LangChain tool, parent the span under that tool's TOOL span.

    The OpenInference LangChain tracer does not make its spans the current OTel span, so
    without this a direct model.chat() from a @tool would hang off the AGENT span instead.
    Returns None (= current OTel context) when not running inside a LangChain run.
    """
    try:
        from openinference.instrumentation.langchain import get_current_span

        span = get_current_span()
    except Exception:
        return None
    return trace.set_span_in_context(span) if span is not None else None


class LlmSpan:
    def __init__(self, span: trace.Span):
        self._span = span

    def set_attribute(self, key: str, value) -> None:
        self._span.set_attribute(key, value)

    def record_response(
        self, text: str, prompt_tokens: Optional[int], completion_tokens: Optional[int]
    ) -> None:
        token_count = {}
        if prompt_tokens is not None:
            token_count["prompt"] = prompt_tokens
        if completion_tokens is not None:
            token_count["completion"] = completion_tokens
        if prompt_tokens is not None and completion_tokens is not None:
            token_count["total"] = prompt_tokens + completion_tokens
        self._span.set_attributes(
            {
                **get_llm_attributes(
                    output_messages=[{"role": "assistant", "content": text}],
                    token_count=token_count or None,
                ),
                **get_output_attributes(text),
            }
        )
