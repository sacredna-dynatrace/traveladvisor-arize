import logging
import os
import sys
import time
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import uvicorn

from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from openinference.instrumentation import (
    get_input_attributes,
    get_metadata_attributes,
    get_output_attributes,
    using_metadata,
)
from openinference.semconv.trace import OpenInferenceSpanKindValues

from utils.tracing import init_tracing, span_kind

# ################
# # CONFIGURE LOGGING
# stdout (kubectl logs) + run.log. Arize AX is traces only, so logs are not exported via OTLP.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("run.log")],
)
for _name in ("httpx", "httpcore", "urllib3", "botocore", "anthropic"):
    logging.getLogger(_name).setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# ################
# # CONFIGURE TRACING (Arize AX / OpenInference) — see utils/tracing.py
# Must run before the models/pipelines below are created so LangChain is already instrumented.
init_tracing(service_name="travel-advisor")

from models.factory import get_model  # noqa: E402
from pipeline.agentic import Agentic  # noqa: E402
from pipeline.basic import Basic  # noqa: E402
from pipeline.langchain import LangChain  # noqa: E402
from utils import format_message  # noqa: E402

otel_tracer = trace.get_tracer("travel-advisor")

## Pipelines

bedrock = get_model()  # Bedrock or Anthropic, see LLM_PROVIDER
basic = Basic()
langchain = LangChain()
agentic = Agentic()

pipelines = {
    "none": basic,
    "rag": langchain,
    "agentic": agentic,
}

############
# CONFIGURE ENDPOINTS

app = FastAPI()

# FastAPI(ASGI) inbound requests -> SERVER span (root of each trace in Arize).
FastAPIInstrumentor.instrument_app(
    app,
    excluded_urls=os.environ.get(
        "OTEL_PYTHON_FASTAPI_EXCLUDED_URLS",
        r"\.(css|js|map|png|jpg|jpeg|svg|ico|woff2?|gif|html)$,/api/v1/info",
    ),
    # drop ASGI http.receive / http.send internal spans
    exclude_spans=["receive", "send"],
)


@app.exception_handler(HTTPException)
async def validation_exception_handler(request, exc):
    return JSONResponse(exc.detail, status_code=500)


####################################
@app.get("/api/v1/completion")
def submit_completion(prompt: str, pipeline: str, lang: str = "en"):
    # OpenInference CHAIN span: the request-level unit Arize shows with input/output.
    # using_metadata() puts pipeline/lang on every LangChain span below it as well.
    metadata = {"pipeline": pipeline, "lang": lang}
    with using_metadata(metadata), otel_tracer.start_as_current_span(
        "travel_answer_generator",
        attributes={
            **span_kind(OpenInferenceSpanKindValues.CHAIN),
            **get_input_attributes(prompt),
            **get_metadata_attributes(metadata=metadata),
        },
    ) as span:
        result = submit_workflow(prompt, pipeline, span, lang)
        span.set_attributes(get_output_attributes(result.get("message", "")))
        return result


@app.get("/api/v1/info")
def info():
    """Active LLM configuration, shown in the demo UI."""
    return {
        "provider": bedrock.provider_name,
        "model": bedrock.model_name,
        "embedding_model": bedrock.embedding_model_name,
        "pipelines": list(pipelines.keys()),
    }


def submit_workflow(prompt: str, pipeline: str, span: trace.Span, lang: str = "en"):
    clean_prompt = prompt.lower().strip()
    if clean_prompt:
        p = pipeline.lower()
        if not p in pipelines:
            span.set_status(trace.status.StatusCode.ERROR, "Unknown pipeline")
            raise HTTPException(
                status_code=404,
                detail=format_message("Sorry, the selected framework doesn't exist"),
            )
        pipeline = pipelines[p]
        logger.info(f"Completion request: pipeline={p} lang={lang} prompt={clean_prompt!r}")
        started = time.perf_counter()
        try:
            result = pipeline.start(bedrock, clean_prompt, lang)
        except Exception:
            logger.exception(f"Completion failed: pipeline={p} lang={lang}")
            raise
        logger.info(
            f"Completion finished: pipeline={p} lang={lang} "
            f"provider={bedrock.provider_name} model={bedrock.model_name} "
            f"elapsed_ms={(time.perf_counter() - started) * 1000:.0f}"
        )
        return result
    else:  # No, or invalid prompt given
        logger.warning("Completion rejected: empty or invalid prompt")
        span.set_status(trace.status.StatusCode.ERROR, "Invalid prompt")
        return format_message("Sorry, the prompt provided is invalid")


####################################
@app.get("/api/v1/thumbsUp")
@otel_tracer.start_as_current_span("/api/v1/thumbsUp")
def thumbs_up(prompt: str):
    logger.info(f"Positive user feedback for search term: {prompt}")


@app.get("/api/v1/thumbsDown")
@otel_tracer.start_as_current_span("/api/v1/thumbsDown")
def thumbs_down(prompt: str):
    logger.info(f"Negative user feedback for search term: {prompt}")


if __name__ == "__main__":
    # Mount static files at the root
    app.mount("/", StaticFiles(directory="./public", html=True), name="public")

    # Run the app using uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
