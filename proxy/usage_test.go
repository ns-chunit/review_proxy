package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/netskope/genai-router/internal/engine"
	"github.com/netskope/genai-router/internal/metrics"
	"github.com/netskope/genai-router/internal/protocol"
	"github.com/netskope/genai-router/internal/routing"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
)

func histogramSum(t *testing.T, vec *prometheus.HistogramVec, labels ...string) float64 {
	t.Helper()
	m := &dto.Metric{}
	err := vec.WithLabelValues(labels...).(prometheus.Histogram).Write(m)
	require.NoError(t, err)
	return m.Histogram.GetSampleSum()
}

func histogramCount(t *testing.T, vec *prometheus.HistogramVec, labels ...string) uint64 {
	t.Helper()
	m := &dto.Metric{}
	err := vec.WithLabelValues(labels...).(prometheus.Histogram).Write(m)
	require.NoError(t, err)
	return m.Histogram.GetSampleCount()
}

func resetUsageMetrics() {
	metrics.UpstreamRequestsTotal.Reset()
	metrics.UpstreamSuccessTotal.Reset()
	metrics.UpstreamErrorTotal.Reset()
	metrics.UpstreamLatency.Reset()
	metrics.GenaiPromptTokens.Reset()
	metrics.GenaiCompletionTokens.Reset()
	metrics.GenaiCachedPromptTokens.Reset()
	metrics.StreamFirstTokenLatency.Reset()
	metrics.StreamInterTokenLatency.Reset()
	metrics.ClientCancelsTotal.Reset()
}

func makeUsageRequest(body string, isStreaming bool, model string) (*http.Request, *protocol.Request) {
	return makeUsageRequestWithProvider(body, isStreaming, model, protocol.ProviderOpenAI)
}

func makeUsageRequestWithProvider(body string, isStreaming bool, model string, provider protocol.ProviderType) (*http.Request, *protocol.Request) {
	parsedReq := &protocol.Request{
		Model:    model,
		Stream:   isStreaming,
		Provider: provider,
		Raw:      []byte(body),
	}
	req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader([]byte(body)))
	ctx := protocol.SetRequestInContext(req.Context(), parsedReq)
	ctx = protocol.SetStreamingInContext(ctx, isStreaming)
	return req.WithContext(ctx), parsedReq
}

func TestUsage_NonStreamingUsageParsing(t *testing.T) {
	resetUsageMetrics()

	responseBody := `{"id":"chatcmpl-1","object":"chat.completion","choices":[{"message":{"content":"Hello"}}],"usage":{"prompt_tokens":13,"total_tokens":16,"completion_tokens":3,"prompt_tokens_details":null}}`

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(responseBody))
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":false}`, false, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)
	assert.JSONEq(t, responseBody, w.Body.String())

	sum := histogramSum(t, metrics.GenaiPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 13.0, sum, 0.001)

	sum = histogramSum(t, metrics.GenaiCompletionTokens, "", "test-model", "POST")
	assert.InDelta(t, 3.0, sum, 0.001)
}

func TestUsage_NonStreamingResponseBodyUnchanged(t *testing.T) {
	resetUsageMetrics()

	responseBody := `{"id":"chatcmpl-1","choices":[{"message":{"content":"Hi"}}],"usage":{"prompt_tokens":10,"completion_tokens":2}}`

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(responseBody))
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":false}`, false, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	assert.JSONEq(t, responseBody, w.Body.String())
}

func TestUsage_StreamingUsageParsing(t *testing.T) {
	resetUsageMetrics()

	sseChunks := []string{
		`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`,
		``,
		`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"Hi"}}]}`,
		``,
		`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":" there"}}]}`,
		``,
		`data: {"id":"chatcmpl-1","choices":[],"usage":{"prompt_tokens":10,"total_tokens":15,"completion_tokens":5}}`,
		``,
		`data: [DONE]`,
		``,
	}

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		for _, chunk := range sseChunks {
			io.WriteString(w, chunk+"\n")
			flusher.Flush()
		}
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":true}`, true, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	body := w.Body.String()
	chunkCount := strings.Count(body, "data: ")
	assert.Equal(t, 5, chunkCount, "should receive all SSE data chunks including [DONE]")

	sum := histogramSum(t, metrics.GenaiPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 10.0, sum, 0.001)

	sum = histogramSum(t, metrics.GenaiCompletionTokens, "", "test-model", "POST")
	assert.InDelta(t, 5.0, sum, 0.001)
}

func TestUsage_StreamingInjectsStreamOptions(t *testing.T) {
	resetUsageMetrics()

	var receivedBody map[string]interface{}
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &receivedBody)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		flusher.Flush()
		io.WriteString(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n\n")
		flusher.Flush()
		io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":true}`, true, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	streamOpts, ok := receivedBody["stream_options"].(map[string]interface{})
	require.True(t, ok, "stream_options should be injected into request body")
	assert.Equal(t, true, streamOpts["include_usage"], "include_usage should be true")
}

func TestUsage_TTFTMeasurement(t *testing.T) {
	resetUsageMetrics()

	sseChunks := []string{
		`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"Hi"}}]}`,
		``,
		`data: {"id":"chatcmpl-1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":1}}`,
		``,
		`data: [DONE]`,
		``,
	}

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		time.Sleep(100 * time.Millisecond)
		for _, chunk := range sseChunks {
			io.WriteString(w, chunk+"\n")
			flusher.Flush()
			time.Sleep(20 * time.Millisecond)
		}
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":true}`, true, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	count := histogramCount(t, metrics.StreamFirstTokenLatency, "vllm", "test-model", "POST", "")
	assert.Greater(t, count, uint64(0), "StreamFirstTokenLatency should be observed")

	sum := histogramSum(t, metrics.StreamFirstTokenLatency, "vllm", "test-model", "POST", "")
	assert.Greater(t, sum, 0.05, "TTFT should be at least 50ms due to backend delay")
}

func TestUsage_InterTokenLatency(t *testing.T) {
	resetUsageMetrics()

	sseChunks := []string{
		`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"one"}}]}`,
		``,
		`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"two"}}]}`,
		``,
		`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"three"}}]}`,
		``,
		`data: {"id":"chatcmpl-1","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3}}`,
		``,
		`data: [DONE]`,
		``,
	}

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		for _, chunk := range sseChunks {
			io.WriteString(w, chunk+"\n")
			flusher.Flush()
			time.Sleep(30 * time.Millisecond)
		}
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":true}`, true, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	count := histogramCount(t, metrics.StreamInterTokenLatency, "vllm", "test-model", "POST", "")
	assert.Greater(t, count, uint64(0), "StreamInterTokenLatency should be observed")
}

func TestUsage_MissingUsageNonStreaming(t *testing.T) {
	resetUsageMetrics()

	responseBody := `{"id":"chatcmpl-1","choices":[{"message":{"content":"Hello"}}]}`

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(responseBody))
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":false}`, false, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)
	assert.JSONEq(t, responseBody, w.Body.String())

	promptCount := testutil.CollectAndCount(metrics.GenaiPromptTokens)
	assert.Equal(t, 0, promptCount, "GenaiPromptTokens should not be observed when usage is absent")

	completionCount := testutil.CollectAndCount(metrics.GenaiCompletionTokens)
	assert.Equal(t, 0, completionCount, "GenaiCompletionTokens should not be observed when usage is absent")

	totalCount := testutil.ToFloat64(metrics.UpstreamRequestsTotal.WithLabelValues("vllm", "test-model", "POST", ""))
	assert.Equal(t, float64(1), totalCount, "UpstreamRequestsTotal should still be incremented")
}

func TestUsage_MissingUsageStreaming(t *testing.T) {
	resetUsageMetrics()

	sseChunks := []string{
		`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"Hi"}}]}`,
		``,
		`data: [DONE]`,
		``,
	}

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		for _, chunk := range sseChunks {
			io.WriteString(w, chunk+"\n")
			flusher.Flush()
		}
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":true}`, true, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	promptCount := testutil.CollectAndCount(metrics.GenaiPromptTokens)
	assert.Equal(t, 0, promptCount, "GenaiPromptTokens should not be observed when usage is absent")
}

func TestUsage_CachedTokensParsing(t *testing.T) {
	resetUsageMetrics()

	responseBody := `{"id":"chatcmpl-1","choices":[{"message":{"content":"Hello"}}],"usage":{"prompt_tokens":100,"total_tokens":105,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":80}}}`

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(responseBody))
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":false}`, false, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	sum := histogramSum(t, metrics.GenaiCachedPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 80.0, sum, 0.001, "cached_tokens should be 80")
}

func TestUsage_CachedTokensStreaming(t *testing.T) {
	resetUsageMetrics()

	sseChunks := []string{
		`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"Hi"}}]}`,
		``,
		`data: {"id":"chatcmpl-1","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":50}}}`,
		``,
		`data: [DONE]`,
		``,
	}

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		for _, chunk := range sseChunks {
			io.WriteString(w, chunk+"\n")
			flusher.Flush()
		}
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":true}`, true, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	sum := histogramSum(t, metrics.GenaiCachedPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 50.0, sum, 0.001, "cached_tokens should be 50")
}

func TestUsage_StreamingChunkSplitAcrossWrites(t *testing.T) {
	resetUsageMetrics()

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)

		chunk := "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n"
		parts := []int{len(chunk) / 3, len(chunk) * 2 / 3, len(chunk)}
		prev := 0
		for _, end := range parts {
			io.WriteString(w, chunk[prev:end])
			flusher.Flush()
			prev = end
		}
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequest(`{"model":"test-model","stream":true}`, true, "test-model")
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	sum := histogramSum(t, metrics.GenaiPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 7.0, sum, 0.001, "should parse usage even when chunks are split across writes")
}

func TestInjectStreamOptions_ExistingFalse(t *testing.T) {
	raw := []byte(`{"model":"test","stream":true,"stream_options":{"include_usage":false}}`)

	result, err := injectStreamOptions(raw)

	require.NoError(t, err)

	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &body))

	streamOpts, ok := body["stream_options"].(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, true, streamOpts["include_usage"])
}

func TestInjectStreamOptions_ExistingTrue(t *testing.T) {
	raw := []byte(`{"model":"test","stream":true,"stream_options":{"include_usage":true}}`)

	result, err := injectStreamOptions(raw)

	require.NoError(t, err)

	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &body))

	streamOpts, ok := body["stream_options"].(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, true, streamOpts["include_usage"])
}

func TestReplaceModelName(t *testing.T) {
	raw := []byte(`{"model":"tenant/netskope/model/qwen3-coder-30b","stream":true}`)

	result, err := replaceModelName(raw, "qwen3-coder-30b")

	require.NoError(t, err)

	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &body))
	assert.Equal(t, "qwen3-coder-30b", body["model"])
	assert.Equal(t, true, body["stream"], "other fields should be preserved")
}

func TestReplaceModelName_PreservesOtherFields(t *testing.T) {
	raw := []byte(`{"model":"tenant/netskope/model/qwen3-coder-30b","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}`)

	result, err := replaceModelName(raw, "qwen3-coder-30b")

	require.NoError(t, err)

	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &body))
	assert.Equal(t, "qwen3-coder-30b", body["model"])

	streamOpts, ok := body["stream_options"].(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, true, streamOpts["include_usage"])
}

func TestReplaceModelName_InvalidJSON(t *testing.T) {
	raw := []byte(`{invalid`)

	_, err := replaceModelName(raw, "qwen3-coder-30b")

	require.Error(t, err)
}

func TestInjectStreamOptions_PreservesOtherKeys(t *testing.T) {
	raw := []byte(`{"model":"test","stream":true,"stream_options":{"include_usage":false,"other_key":"value"}}`)

	result, err := injectStreamOptions(raw)

	require.NoError(t, err)

	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &body))

	streamOpts, ok := body["stream_options"].(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, true, streamOpts["include_usage"])
	assert.Equal(t, "value", streamOpts["other_key"])
}

func TestUsage_AnthropicNonStreaming(t *testing.T) {
	resetUsageMetrics()

	responseBody := `{"id":"msg_123","type":"message","role":"assistant","content":[{"type":"text","text":"Hello"}],"model":"claude-sonnet-4-5","usage":{"input_tokens":15,"output_tokens":25,"cache_read_input_tokens":5}}`

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(responseBody))
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequestWithProvider(`{"model":"test-model","stream":false}`, false, "test-model", protocol.ProviderAnthropic)
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)
	assert.JSONEq(t, responseBody, w.Body.String())

	sum := histogramSum(t, metrics.GenaiPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 15.0, sum, 0.001)

	sum = histogramSum(t, metrics.GenaiCompletionTokens, "", "test-model", "POST")
	assert.InDelta(t, 25.0, sum, 0.001)

	sum = histogramSum(t, metrics.GenaiCachedPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 5.0, sum, 0.001)
}

func TestUsage_AnthropicStreaming(t *testing.T) {
	resetUsageMetrics()

	sseChunks := []string{
		`event: message_start`,
		`data: {"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":3,"output_tokens":1}}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","delta":{"type":"text_delta","text":" there"}}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","usage":{"output_tokens":2}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	}

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		for _, chunk := range sseChunks {
			io.WriteString(w, chunk+"\n")
			flusher.Flush()
		}
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequestWithProvider(`{"model":"test-model","stream":true}`, true, "test-model", protocol.ProviderAnthropic)
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	body := w.Body.String()
	dataCount := strings.Count(body, "data: ")
	assert.Equal(t, 5, dataCount, "all Anthropic data lines should be forwarded to client")

	sum := histogramSum(t, metrics.GenaiPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 10.0, sum, 0.001)

	sum = histogramSum(t, metrics.GenaiCompletionTokens, "", "test-model", "POST")
	assert.InDelta(t, 2.0, sum, 0.001)

	sum = histogramSum(t, metrics.GenaiCachedPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 3.0, sum, 0.001)

	ttftCount := histogramCount(t, metrics.StreamFirstTokenLatency, "vllm", "test-model", "POST", "")
	assert.Greater(t, ttftCount, uint64(0), "StreamFirstTokenLatency should be observed (first text_delta)")
}

func TestUsage_AnthropicStreamingCachedTokens(t *testing.T) {
	resetUsageMetrics()

	sseChunks := []string{
		`event: message_start`,
		`data: {"type":"message_start","message":{"usage":{"input_tokens":50,"cache_read_input_tokens":42,"output_tokens":1}}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","usage":{"output_tokens":1}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	}

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		for _, chunk := range sseChunks {
			io.WriteString(w, chunk+"\n")
			flusher.Flush()
		}
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequestWithProvider(`{"model":"test-model","stream":true}`, true, "test-model", protocol.ProviderAnthropic)
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	sum := histogramSum(t, metrics.GenaiCachedPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 42.0, sum, 0.001, "cache_read_input_tokens should be captured from message_start")
}

func TestUsage_AnthropicNonStreaming_NoCachedTokens(t *testing.T) {
	resetUsageMetrics()

	responseBody := `{"id":"msg_123","type":"message","role":"assistant","content":[{"type":"text","text":"Hello"}],"model":"claude-sonnet-4-5","usage":{"input_tokens":15,"output_tokens":25}}`

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(responseBody))
	}))
	defer backend.Close()

	logger := zap.NewNop()
	proxy := NewProxy(logger)
	backendConfig := routing.Backend{URL: backend.URL, Engine: engine.EngineVLLM}

	req, _ := makeUsageRequestWithProvider(`{"model":"test-model","stream":false}`, false, "test-model", protocol.ProviderAnthropic)
	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	sum := histogramSum(t, metrics.GenaiPromptTokens, "", "test-model", "POST")
	assert.InDelta(t, 15.0, sum, 0.001)

	sum = histogramSum(t, metrics.GenaiCompletionTokens, "", "test-model", "POST")
	assert.InDelta(t, 25.0, sum, 0.001)

	cachedCount := testutil.CollectAndCount(metrics.GenaiCachedPromptTokens)
	assert.Equal(t, 0, cachedCount, "cached tokens should not be observed when cache_read_input_tokens is absent")
}
