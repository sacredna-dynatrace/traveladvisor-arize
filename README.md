# EasyTravel Bedrock - Travel Advisor (Arize AX)

Python(FastAPI)로 작성한 여행 조언 데모 앱입니다. LLM 호출, RAG, Agent 동작을 [OpenInference](https://github.com/Arize-ai/openinference)(OpenTelemetry 기반)로 계측해 [Arize AX](https://arize.com/docs/ax)로 보냅니다.
LLM은 [Anthropic Claude API](https://docs.anthropic.com/)(기본)과 [Amazon Bedrock](https://aws.amazon.com/bedrock/) 중 하나를 씁니다.

> [sacredna-dynatrace/traveladvisor](https://github.com/sacredna-dynatrace/traveladvisor/tree/amazon-bedrock)의 `amazon-bedrock` 브랜치(Traceloop → Dynatrace)를 바탕으로, 계측을 Arize AX로 바꾼 버전입니다.

## 주요 기능

* **파이프라인 3종** (UI에서 선택)

  | 파이프라인 | 동작 |
  |---|---|
  | `none` | LLM을 한 번 호출 |
  | `rag` | LangChain으로 `destinations/` 문서를 검색한 뒤 호출 |
  | `agentic` | LangChain Agent가 `valid_city` 등 Tool을 스스로 골라 여러 번 호출 |

* **LLM Provider 전환**: `LLM_PROVIDER=anthropic`(기본) 또는 `bedrock`. Bedrock은 Converse API를 씁니다.
* **Arize AX 계측**: 요청마다 하나의 Trace에 CHAIN → AGENT → TOOL → LLM / RETRIEVER Span이 OpenInference 규약(`openinference.span.kind`, `llm.*`, `input.value`/`output.value`)으로 기록됩니다.
* **한국어 데모 UI**: 응답 언어(ko/en) 선택, 파이프라인 비교, 아키텍처 설명. 영문 원본 UI는 `public/index-original-en.html`에 남겨 두었습니다.

## 계측 구조

| 위치 | Span | 설명 |
|---|---|---|
| `FastAPIInstrumentor` | `GET /api/v1/completion` | HTTP 요청 (Trace root) |
| `app.py` | `travel_answer_generator` (CHAIN) | 요청 입력/출력, `metadata.pipeline`·`metadata.lang` |
| `pipeline/agentic.py` | `travel-advisor-agent` (AGENT) | `agent.name`, Agent 입력/최종 답변 |
| `LangChainInstrumentor` | RunnableSequence, VectorStoreRetriever, ChatBedrockConverse / ChatAnthropic, Tool | LangChain 체인·검색·LLM·Tool 호출 (messages, token count) |
| `utils/tracing.py` `llm_span()` | `bedrock.converse` / `anthropic.messages` (LLM) | `Model.chat()`의 SDK 직접 호출 (`none` 파이프라인, Agent Tool 내부) |

`openinference-instrumentation-bedrock` / `-anthropic`은 쓰지 않습니다. 이 둘을 LangChain 계측과 같이 켜면 LangChain LLM 호출마다 LLM Span이 두 번(LangChain + SDK) 생겨 Arize에서 Token·비용이 2배로 집계되기 때문입니다. 그래서 LangChain을 거치지 않는 `Model.chat()`만 직접 LLM Span으로 감쌌습니다.

`using_metadata()`로 넣은 `pipeline`/`lang`은 하위 LangChain Span에도 전파되므로 Arize에서 `metadata.pipeline`으로 필터링할 수 있습니다.

## 엔드포인트

| 경로 | 설명 |
|---|---|
| `/` | 데모 UI |
| `/guide.html` | Agent 동작 원리와 Arize AX(OpenInference) 적용 가이드 |
| `/api/v1/completion?prompt=...&pipeline=none\|rag\|agentic&lang=ko\|en` | 답변 생성 |
| `/api/v1/info` | 현재 Provider·Model·Embedding 모델·파이프라인 목록 |
| `/api/v1/thumbsUp`, `/api/v1/thumbsDown` | 사용자 피드백 |

## 설정값

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `ARIZE_SPACE_ID` / `ARIZE_API_KEY` | - | Arize AX > Settings > API Keys. 없으면 계측 없이(no-op) 앱만 실행 |
| `ARIZE_PROJECT_NAME` | `travel-advisor` | Arize Tracing project 이름 |
| `ARIZE_COLLECTOR_ENDPOINT` | `https://otlp.arize.com/v1` | EU 리전이면 `https://otlp.eu-west-1a.arize.com/v1` |
| `LLM_PROVIDER` | `anthropic` | `anthropic` 또는 `bedrock` |
| `AWS_DEFAULT_REGION` | `us-east-1` | Bedrock 리전 |
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | - | Bedrock 인증 |
| `AWS_MODEL` | `us.amazon.nova-2-lite-v1:0` | Converse API를 지원하는 모델 또는 inference profile ID |
| `AWS_EMBEDDING_MODEL` | `amazon.titan-embed-text-v2:0` | Bedrock RAG 임베딩 |
| `AWS_GUARDRAIL_ID` / `AWS_GUARDRAIL_VERSION` | - / `DRAFT` | 선택 |
| `ANTHROPIC_API_KEY` | - | 기본(`anthropic`) Provider 사용 시 필요 |
| `ANTHROPIC_MODEL` | `claude-haiku-4-5-20251001` | Anthropic 모델 |
| `LOCAL_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Anthropic 사용 시 RAG 임베딩(fastembed, 이미지에 포함) |

K8S에서는 `deployment.sh`가 이 값들을 Secret(`bedrock`, `llm`, `arize`)으로 만들고, 앱은 환경 변수가 없으면 `/etc/secrets`(`arize-space-id`, `arize-api-key`, `arize-project-name` 등)에서 읽습니다.

## GitHub Codespaces에서 실행

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/sacredna-dynatrace/traveladvisor-arize?quickstart=1)

Codespace를 만들 때 `ARIZE_SPACE_ID`, `ARIZE_API_KEY`, `AWS_*`, `LLM_PROVIDER`, `ANTHROPIC_API_KEY`를 입력하면 `post-create.sh`가 kind 클러스터 생성부터 배포까지 자동으로 진행합니다. 배포가 끝나면 **포트** 탭에서 `30100`(travel-advisor User Interface)을 엽니다.

## 로컬 실행 (Python 3.11)

```bash
pip install -r requirements.txt

export LLM_PROVIDER=anthropic       # 또는 bedrock
export AWS_DEFAULT_REGION=us-east-1
export AWS_ACCESS_KEY_ID=<YOUR_AWS_KEY>
export AWS_SECRET_ACCESS_KEY=<YOUR_AWS_SECRET>
export AWS_MODEL=us.amazon.nova-2-lite-v1:0
export AWS_EMBEDDING_MODEL=amazon.titan-embed-text-v2:0
export ANTHROPIC_API_KEY=<YOUR_ANTHROPIC_KEY>   # 기본(anthropic) Provider
export ARIZE_SPACE_ID=<YOUR_ARIZE_SPACE_ID>
export ARIZE_API_KEY=<YOUR_ARIZE_API_KEY>

python app.py                         # http://localhost:8080
```

## 로컬 K8S(kind)에 배포

[Docker](https://docs.docker.com/engine/install/)와 [kind](https://kind.sigs.k8s.io/)가 필요합니다.

```bash
kind create cluster --config .devcontainer/kind-cluster.yml --wait 300s

export LLM_PROVIDER=anthropic       # 또는 bedrock
export AWS_DEFAULT_REGION=us-east-1
export AWS_ACCESS_KEY_ID=<YOUR_AWS_KEY>
export AWS_SECRET_ACCESS_KEY=<YOUR_AWS_SECRET>
export AWS_MODEL=us.amazon.nova-2-lite-v1:0
export AWS_EMBEDDING_MODEL=amazon.titan-embed-text-v2:0
export AWS_GUARDRAIL_ID=<OPTIONAL_YOUR_AWS_BEDROCK_GUARDRAIL>
export ANTHROPIC_API_KEY=<YOUR_ANTHROPIC_KEY>   # 기본(anthropic) Provider
export ARIZE_SPACE_ID=<YOUR_ARIZE_SPACE_ID>
export ARIZE_API_KEY=<YOUR_ARIZE_API_KEY>
export ARIZE_PROJECT_NAME=travel-advisor        # 선택

.devcontainer/deployment.sh
```

이미지를 로컬에서 빌드해 kind에 올리고(`travel-advisor:local`), `travel-advisor` 네임스페이스에 배포합니다. UI는 NodePort `30100`으로 열립니다.

코드를 고친 뒤 다시 배포하려면:

```bash
docker build -t travel-advisor:local .
kind load docker-image travel-advisor:local --name kind
kubectl -n travel-advisor rollout restart deploy/travel-advisor
```

## Kubernetes resource 속성

`deployment/travel-advisor.yaml`은 Downward API와 `OTEL_RESOURCE_ATTRIBUTES`로 `k8s.cluster.uid`, `k8s.namespace.name`, `k8s.pod.name/uid`, `k8s.node.name`, `k8s.workload.kind/name`, `k8s.container.name`을 붙입니다. `arize.otel.register()`가 이 값을 resource에 합치므로 Arize에서 어떤 pod의 Trace인지 구분할 수 있습니다.

## 로그

Arize AX는 Trace만 받으므로 앱 로그는 OTLP로 보내지 않고 stdout(`kubectl logs`)과 `run.log`에 남깁니다.

## Arize AX에서 확인

* **Tracing > `travel-advisor` project**: 요청별 Trace, Span 트리, LLM 입력/출력 messages, Token 수, latency
* **Filter 예시**: `metadata.pipeline = 'agentic'`, `span_kind = 'LLM'`, `llm.model_name = 'us.amazon.nova-2-lite-v1:0'`
* **Agent**: `travel-advisor-agent`(AGENT) 아래 Tool(`valid_city`, `travel_advice`, `movie_quote`) 호출과 Tool 내부 LLM 호출

## 참고

* [Arize AX Tracing 문서](https://arize.com/docs/ax/observe/tracing)
* [OpenInference LangChain instrumentation](https://github.com/Arize-ai/openinference/tree/main/python/instrumentation/openinference-instrumentation-langchain)
* [Amazon Bedrock Getting Started](https://docs.aws.amazon.com/bedrock/latest/userguide/getting-started.html)
