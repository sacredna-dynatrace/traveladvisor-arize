# AI Coding Agent Instructions

## 프로젝트 개요

easyTravel **Travel Advisor**: Python(FastAPI) + LangChain으로 만든 여행 조언 데모 앱입니다.
LLM 호출·RAG·Agent 동작을 **OpenInference**(OpenTelemetry 기반)로 계측해 **Arize AX**로 보냅니다.

- 원본: `sacredna-dynatrace/traveladvisor`의 `amazon-bedrock` 브랜치(Traceloop → Dynatrace). 원격 `upstream`
- 이 저장소: `sacredna-dynatrace/traveladvisor-arize` (`main`). 원격 `origin`
- LLM Provider: `LLM_PROVIDER=anthropic`(기본, Claude API) 또는 `bedrock`(Converse API)
- 실행 환경: Docker 이미지 `python:3.11-bookworm` → kind(Kubernetes), GitHub Codespaces

## 소스 구조

```text
app.py                     # FastAPI 엔드포인트. init_tracing() → 모델·파이프라인 생성 순서 유지
utils/tracing.py           # Arize 연결(register), LangChain 계측, SDK 직접 호출용 llm_span()
utils/secrets.py           # /etc/secrets/<name> 읽기 (env var가 없을 때)
models/                    # Model 추상 클래스, bedrock.py / anthropic_claude.py, factory.py(LLM_PROVIDER)
pipeline/                  # basic.py(none) / langchain.py(rag, FAISS) / agentic.py(LangChain Agent + AGENT Span)
tools/                     # Agent Tool(@tool): valid_city / travel_advice / movie_quote
destinations/*.html        # RAG 문서. sydney.html에는 데모용으로 일부러 틀린 정보가 들어 있음 — 고치지 말 것
public/index.html          # 한국어 데모 UI (index-original-en.html은 영문 원본, 수정 대상 아님)
public/guide.html          # Agent 동작 원리 + Arize AX(OpenInference) 적용 가이드
deployment/travel-advisor.yaml  # k8s Deployment (Secret: bedrock, llm, arize / k8s.* resource 속성)
.devcontainer/             # Codespaces: post-create.sh → kind 생성 → deployment.sh(이미지 빌드·Secret·배포)
docs/, mkdocs.yaml         # 원본(Dynatrace) 문서 사이트. 아직 Arize로 바꾸지 않음 — 수정 전 사용자에게 확인
```

## 계측(Tracing) 규칙

Span 구조 (agentic 예시):

```text
GET /api/v1/completion                 FastAPIInstrumentor (root)
 └ travel_answer_generator   [CHAIN]   app.py, using_metadata(pipeline, lang)
    └ travel-advisor-agent   [AGENT]   pipeline/agentic.py
       └ AgentExecutor ...             LangChainInstrumentor (자동)
          ├ ChatAnthropic / ChatBedrockConverse [LLM]
          └ valid_city [TOOL]
             └ anthropic.messages / bedrock.converse [LLM]   utils/tracing.py llm_span()
```

- **Provider Instrumentor(`openinference-instrumentation-bedrock` / `-anthropic`)를 추가하지 말 것.**
  LangChain LLM 호출마다 LLM Span이 두 번 생겨 Arize에서 Token·비용이 2배로 집계된다.
  LangChain을 거치지 않는 SDK 직접 호출(`Model.chat()`)만 `llm_span()`으로 감싼다.
- 새 모델 클래스나 SDK 직접 호출을 추가하면 `llm_span()` + `record_response()`(Token 포함)로 감쌀 것.
- `init_tracing()`은 LangChain 객체·LLM 클라이언트를 만들기 **전에** 호출되어야 한다 (`app.py` import 순서).
- OpenInference LangChain Tracer는 자기 Span을 OTel current span으로 설정하지 않는다.
  Tool 안에서 만드는 Span은 `_langchain_parent_context()`로 TOOL Span을 부모로 지정한다.
- Span 속성은 문자열을 직접 쓰지 말고 `openinference.instrumentation`의 `get_*_attributes()` 헬퍼를 쓴다
  (`openinference.span.kind`, `input.value`, `llm.token_count.*` 등 규약 이름이 정확해야 Arize가 인식).
- Arize 설정: `ARIZE_SPACE_ID`, `ARIZE_API_KEY`, `ARIZE_PROJECT_NAME`(기본 travel-advisor), `ARIZE_COLLECTOR_ENDPOINT`(EU 리전).
  env var → `/etc/secrets/arize-*` 순서로 읽고, 둘 다 없으면 tracing 없이 실행된다.
  Space ID는 base64 값(`...==`)이다. Arize 화면 URL의 `%3D%3D`를 그대로 넣지 말 것.
- Arize AX는 trace만 받는다. 로그는 stdout + `run.log`로만 남긴다.

## 의존성

- `requirements.txt`는 버전을 고정한다. 패키지를 올리거나 추가하면 **Docker 대상(Linux, Python 3.11)** 기준으로 해석되는지 확인:

  ```bash
  pip install --dry-run --ignore-installed --only-binary=:all: --python-version 3.11 \
    --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 \
    --implementation cp --target <임시폴더> -r requirements.txt
  ```

- 이 PC의 로컬 Python은 3.13(Windows)이라 `lxml==5.2.2`, `fastembed`(mmh3) 등 일부 고정 버전은 빌드되지 않는다.
  로컬 검증은 scratchpad의 별도 venv에서 필요한 패키지만 설치해서 한다. 저장소 안에 venv를 만들지 말 것.

## 검증

Docker가 없으면 실제 이미지 빌드·배포는 확인할 수 없다. 대신 아래로 확인하고, 하지 못한 검증은 결과 보고에 밝힌다.

1. **Span 트리 smoke test**: `opentelemetry.sdk ... InMemorySpanExporter`로 전역 TracerProvider를 만들고
   `LangChainInstrumentor`를 붙인 뒤, `boto3.client`를 botocore `Stubber`로 감싸 Bedrock 응답을 흉내 낸다.
   `fastapi.testclient.TestClient(app.app)`로 `none` / `rag` / `agentic`을 호출해 Span 종류·부모 관계·Token 수를 확인한다.
   (`utils.tracing.init_tracing`은 실제 Arize로 보내지 않도록 대체한다.)
2. **정적 검사**: `python -m pyflakes app.py utils models pipeline tools`
3. **HTML 수정 시**: 태그 짝과 `#anchor` 링크가 깨지지 않았는지 확인.
4. **실제 확인**: 배포 후 Arize AX → Tracing → `travel-advisor` 프로젝트에 trace가 들어오는지 (사용자 환경에서).

## 배포

```bash
docker build -t travel-advisor:local .
kind load docker-image travel-advisor:local --name kind
kubectl -n travel-advisor rollout restart deploy/travel-advisor
```

최초 배포·Secret 생성은 `.devcontainer/deployment.sh`. Secret 이름: `bedrock`, `llm`, `arize`.

## 작업 규칙

- UI(`public/*.html`)와 가이드, README는 한국어로 쓴다. 문장은 짧고 쉽게.
- Arize·OpenInference API, 패키지 이름, 헤더 이름 등 외부 사실은 설치된 패키지 코드나 `pip index` / `npm view`로 확인한 뒤 쓴다. 추측으로 쓰지 말 것.
- Windows 환경이라 git `autocrlf`가 켜져 있다. `.sh` 파일은 LF를 유지해야 하므로 Python `write_text()`로 고쳐 쓰지 말고 Edit 도구를 쓴다.
- 커밋·push는 사용자가 요청할 때만. 커밋 대상에 키·토큰이 들어가지 않게 한다.
