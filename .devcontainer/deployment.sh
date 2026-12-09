#!/usr/bin/env bash

# Titan Text G1 models are End-of-Life, so the prebuilt image (thisthatdc/travel-advisor:v0.3.0-bedrock)
# no longer works. Build the app from this repo (Bedrock Converse API) and load it into kind.
docker build -t travel-advisor:local .
kind load docker-image travel-advisor:local --name kind

kubectl create namespace travel-advisor

# Create secrets
kubectl -n travel-advisor create secret generic bedrock \
  --from-literal=region=$AWS_DEFAULT_REGION \
  --from-literal=key=$AWS_ACCESS_KEY_ID \
  --from-literal=secret=$AWS_SECRET_ACCESS_KEY \
  --from-literal=embedding=$AWS_EMBEDDING_MODEL \
  --from-literal=model=$AWS_MODEL \
  --from-literal=guardrail=$AWS_GUARDRAIL_ID \
  --from-literal=guardrail-version=${AWS_GUARDRAIL_VERSION:-DRAFT}

# LLM provider: "anthropic" (default, Claude via Anthropic API) or "bedrock"
kubectl -n travel-advisor create secret generic llm \
  --from-literal=provider=${LLM_PROVIDER:-anthropic} \
  --from-literal=anthropic-key=$ANTHROPIC_API_KEY \
  --from-literal=anthropic-model=${ANTHROPIC_MODEL:-claude-haiku-4-5-20251001}

# Arize AX: traces are sent directly from the app to otlp.arize.com (OpenInference / OTLP gRPC)
#   ARIZE_SPACE_ID / ARIZE_API_KEY : Arize AX > Settings > API Keys (Space ID도 같은 화면)
#   ARIZE_PROJECT_NAME             : Arize에 보이는 Tracing project 이름 (기본 travel-advisor)
kubectl -n travel-advisor create secret generic arize \
  --from-literal=arize-space-id="$ARIZE_SPACE_ID" \
  --from-literal=arize-api-key="$ARIZE_API_KEY" \
  --from-literal=arize-project-name="${ARIZE_PROJECT_NAME:-travel-advisor}"

# Kubernetes cluster identity for OTel resource attributes (k8s.cluster.uid / k8s.cluster.name)
#   Arize span의 resource 속성으로 들어가 어떤 cluster/pod에서 온 trace인지 구분할 수 있다
kubectl -n travel-advisor create configmap k8s-cluster-info \
  --from-literal=cluster-uid="$(kubectl get namespace kube-system -o jsonpath='{.metadata.uid}')" \
  --from-literal=cluster-name="${K8S_CLUSTER_NAME:-kind-kind}" \
  --dry-run=client -o yaml | kubectl apply -f -

# Deploy the application
kubectl apply -f deployment/travel-advisor.yaml -n travel-advisor

# Wait for travel advisor system to be ready
echo "Waiting for Travel Advisor to be ready"
kubectl -n travel-advisor wait --for=condition=Ready pod --all --timeout=10m
