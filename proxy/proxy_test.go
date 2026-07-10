package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/netskope/genai-router/internal/engine"
	"github.com/netskope/genai-router/internal/metrics"
	"github.com/netskope/genai-router/internal/protocol"
	"github.com/netskope/genai-router/internal/routing"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
)

func TestProxy_TransportCaching(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	// Create a fake backend
	backendCalled := 0
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		backendCalled++
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"ok": true}`))
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL: backend.URL,
	}

	// Make 3 requests to the same backend
	for i := 0; i < 3; i++ {
		req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
		w := httptest.NewRecorder()

		proxy.ServeHTTP(w, req, backendConfig)

		require.Equal(t, http.StatusOK, w.Code)
	}

	// Verify backend was called 3 times
	assert.Equal(t, 3, backendCalled)

	// Verify transport was cached (should only have 1 transport for same backend, non-streaming)
	transportCount := 0
	proxy.transports.Range(func(key, value interface{}) bool {
		transportCount++
		return true
	})

	// Should have exactly 1 cached transport (same backend, non-streaming)
	assert.Equal(t, 1, transportCount, "should cache transport for reuse")
}

func TestProxy_SeparateTransportsForStreamingAndNonStreaming(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL: backend.URL,
	}

	// Make non-streaming request
	req1 := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	nonStreamingReq := &protocol.Request{Stream: false}
	ctx1 := protocol.SetRequestInContext(req1.Context(), nonStreamingReq)
	ctx1 = protocol.SetStreamingInContext(ctx1, false)
	req1 = req1.WithContext(ctx1)
	w1 := httptest.NewRecorder()
	proxy.ServeHTTP(w1, req1, backendConfig)

	// Make streaming request
	req2 := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	streamingReq := &protocol.Request{Stream: true}
	ctx2 := protocol.SetRequestInContext(req2.Context(), streamingReq)
	ctx2 = protocol.SetStreamingInContext(ctx2, true)
	req2 = req2.WithContext(ctx2)
	w2 := httptest.NewRecorder()
	proxy.ServeHTTP(w2, req2, backendConfig)

	// Count cached transports (streaming + non-streaming)
	transportCount := 0
	proxy.transports.Range(func(key, value interface{}) bool {
		transportCount++
		return true
	})

	assert.Equal(t, 2, transportCount, "should have one cached transport for streaming and one for non-streaming")
}

func TestProxy_ErrorHandling(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	// Invalid backend URL
	backendConfig := routing.Backend{
		URL: "http://non-existent-backend-12345:9999",
	}

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	proxy.ServeHTTP(w, req, backendConfig)

	// Should return 502 Bad Gateway
	assert.Equal(t, http.StatusBadGateway, w.Code)
}

func TestProxy_InvalidBackendURL(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	// Malformed URL
	backendConfig := routing.Backend{
		URL: "://invalid-url",
	}

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	proxy.ServeHTTP(w, req, backendConfig)

	// Should return 500 Internal Server Error
	assert.Equal(t, http.StatusInternalServerError, w.Code)
}

func TestProxy_StreamingSSEChunks(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	// Create a backend that sends SSE chunks with delays
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")

		flusher, ok := w.(http.Flusher)
		require.True(t, ok, "ResponseWriter should support flushing")

		// Send 3 SSE chunks
		for i := 0; i < 3; i++ {
			data := "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"
			_, err := io.WriteString(w, data)
			require.NoError(t, err)
			flusher.Flush()
		}
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL: backend.URL,
	}

	// Create streaming request
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	streamingReq := &protocol.Request{Stream: true}
	ctx := protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	// Verify response
	assert.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "text/event-stream", w.Header().Get("Content-Type"))

	// Verify we received all chunks
	body := w.Body.String()
	chunks := strings.Count(body, "data: ")
	assert.Equal(t, 3, chunks, "should receive all 3 SSE chunks")
}

func TestProxy_NonStreamingResponse(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	// Create a backend that returns JSON
	expectedResponse := `{"id":"test","choices":[{"message":{"content":"Hello"}}]}`
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(expectedResponse))
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL: backend.URL,
	}

	// Create non-streaming request
	req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader([]byte(`{"model":"test"}`)))
	nonStreamingReq := &protocol.Request{Stream: false}
	ctx := protocol.SetRequestInContext(req.Context(), nonStreamingReq)
	ctx = protocol.SetStreamingInContext(ctx, false)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	// Verify response
	assert.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	assert.Equal(t, expectedResponse, w.Body.String())
}

func TestProxy_SessionAffinityHeaderForwarding(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	// Track received headers
	var receivedHeaders http.Header
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		receivedHeaders = r.Header.Clone()
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"ok": true}`))
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL: backend.URL,
	}

	// Test with x-session-affinity header
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.Header.Set("x-session-affinity", "session-abc-123")
	req.Header.Set("Content-Type", "application/json")

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	// Verify response
	require.Equal(t, http.StatusOK, w.Code)

	// Verify header was forwarded to backend
	assert.Equal(t, "session-abc-123", receivedHeaders.Get("X-Session-Affinity"),
		"x-session-affinity header should be forwarded to backend")
}

func TestProxy_StreamingTimeout(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	// Create backend with 600s timeout
	backendConfig := routing.Backend{
		URL:     "http://localhost:9999", // Won't actually connect
		Timeout: 600 * time.Second,
	}

	// Streaming transport is clamped to 30s regardless of backend timeout.
	streamingTransport := proxy.createTransport(backendConfig, true)
	assert.Equal(t, 30*time.Second, streamingTransport.ResponseHeaderTimeout,
		"Streaming transport should use 30s timeout")

	// Non-streaming transport uses the backend's configured timeout.
	nonStreamingTransport := proxy.createTransport(backendConfig, false)
	assert.Equal(t, 600*time.Second, nonStreamingTransport.ResponseHeaderTimeout,
		"Non-streaming transport should use backend timeout")
}

func TestProxy_CancellationPropagation(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	// Track whether backend received cancellation
	backendCancelled := make(chan bool, 1)

	// Create a backend that simulates long streaming generation
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)

		flusher, _ := w.(http.Flusher)

		// Send first chunk
		io.WriteString(w, "data: chunk1\n\n")
		flusher.Flush()

		// Simulate long generation - check if context gets cancelled
		select {
		case <-r.Context().Done():
			// Context was cancelled! Backend detected client disconnect
			backendCancelled <- true
			return
		case <-time.After(5 * time.Second):
			// Should not reach here in test (client will cancel first)
			backendCancelled <- false
		}
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL: backend.URL,
	}

	// Create streaming request with cancellable context
	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil).WithContext(ctx)
	streamingReq := &protocol.Request{Stream: true}
	ctx = protocol.SetRequestInContext(ctx, streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	// Start proxy request in goroutine
	done := make(chan bool)
	go func() {
		w := httptest.NewRecorder()
		proxy.ServeHTTP(w, req, backendConfig)
		done <- true
	}()

	// Wait a bit for first chunk to be sent
	time.Sleep(100 * time.Millisecond)

	// Simulate client disconnecting (e.g., user closes browser tab)
	cancel()

	// Wait for backend to detect cancellation
	select {
	case cancelled := <-backendCancelled:
		assert.True(t, cancelled, "backend should detect client cancellation")
	case <-time.After(2 * time.Second):
		t.Fatal("backend did not detect cancellation within timeout")
	}

	// Wait for proxy to finish
	<-done
}

func TestProxy_CancelPropagationLatency(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	// Channel to receive the timestamp when the backend detects cancellation
	backendCancelTime := make(chan time.Time, 1)

	// Create a backend that streams SSE chunks continuously and records
	// when its context is cancelled (i.e., when the client disconnect
	// propagates through the proxy to the upstream request context).
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)

		for i := 0; ; i++ {
			select {
			case <-r.Context().Done():
				backendCancelTime <- time.Now()
				return
			default:
			}
			chunk := fmt.Sprintf("data: {\"choices\":[{\"delta\":{\"content\":\"token%d\"}}]}\n\n", i)
			w.Write([]byte(chunk))
			flusher.Flush()
			time.Sleep(20 * time.Millisecond)
		}
	}))
	defer backend.Close()

	backendConfig := routing.Backend{URL: backend.URL}

	// Create streaming request with a cancellable context
	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil).WithContext(ctx)
	streamingReq := &protocol.Request{Model: "test-model", Stream: true}
	ctx = protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	// Start the proxy request in a goroutine
	done := make(chan struct{})
	go func() {
		w := httptest.NewRecorder()
		proxy.ServeHTTP(w, req, backendConfig)
		close(done)
	}()

	// Wait for streaming to start (first chunk received and connection established)
	time.Sleep(100 * time.Millisecond)

	// Record the moment we simulate client disconnect
	cancelTime := time.Now()
	cancel()

	// Wait for the backend to report its cancellation timestamp
	var latency time.Duration
	select {
	case backendTime := <-backendCancelTime:
		latency = backendTime.Sub(cancelTime)
	case <-time.After(2 * time.Second):
		t.Fatal("backend did not detect cancellation within 2s timeout")
	}

	t.Logf("cancel propagation latency: %v", latency)
	assert.Less(t, latency, 200*time.Millisecond,
		"cancellation should propagate to backend within 200ms (REQ-C-002: <100ms typical, <50ms design target)")

	// Verify the proxy goroutine returns promptly after cancellation
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("proxy did not return within 2s after client cancellation")
	}
}

func TestProxy_ClientCancellationDetected(t *testing.T) {
	metrics.ClientCancelsTotal.Reset()

	core, recorded := observer.New(zap.DebugLevel)
	logger := zap.New(core)
	proxy := NewProxy(logger)

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)

		flusher, _ := w.(http.Flusher)

		_, err := io.WriteString(w, "data: chunk1\n\n")
		require.NoError(t, err)
		flusher.Flush()

		select {
		case <-r.Context().Done():
			return
		case <-time.After(5 * time.Second):
			return
		}
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL: backend.URL,
	}

	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil).WithContext(ctx)
	req.Header.Set("x-ns-aig-tenant-id", "tenant-001")
	streamingReq := &protocol.Request{Model: "test-model", Stream: true}
	ctx = protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	done := make(chan struct{})
	go func() {
		w := httptest.NewRecorder()
		proxy.ServeHTTP(w, req, backendConfig)
		close(done)
	}()

	time.Sleep(100 * time.Millisecond)

	cancel()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("proxy did not return after client cancellation")
	}

	cancelCount := testutil.ToFloat64(metrics.ClientCancelsTotal.WithLabelValues("tenant-001", "test-model", "POST"))
	assert.Equal(t, float64(1), cancelCount,
		"genai_router_client_cancels_total should be incremented on client disconnect")

	filtered := recorded.FilterMessage("client canceled request").
		FilterField(zap.String("model", "test-model"))
	assert.Equal(t, 1, filtered.Len(),
		"should log 'client canceled request' with the model name")
}

func TestProxy_NoCancellationMetricOnNormalCompletion(t *testing.T) {
	metrics.ClientCancelsTotal.Reset()

	logger := zap.NewNop()
	proxy := NewProxy(logger)

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"ok": true}`))
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL: backend.URL,
	}

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.Header.Set("x-ns-aig-tenant-id", "tenant-001")
	streamingReq := &protocol.Request{Model: "test-model", Stream: false}
	ctx := protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, false)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)

	cancelCount := testutil.ToFloat64(metrics.ClientCancelsTotal.WithLabelValues("tenant-001", "test-model", "POST"))
	assert.Equal(t, float64(0), cancelCount,
		"genai_router_client_cancels_total should not be incremented on normal completion")
}

func TestProxy_StripsConnectionTokenHeaders(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	var gotCustom bool
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotCustom = r.Header.Get("X-Custom") != ""
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		flusher.Flush()
	}))
	defer backend.Close()

	backendConfig := routing.Backend{URL: backend.URL}
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.Header.Set("Connection", "close, X-Custom")
	req.Header.Set("X-Custom", "value")
	streamingReq := &protocol.Request{Stream: true}
	ctx := protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	assert.False(t, gotCustom, "X-Custom listed in Connection token should be stripped from upstream")
}

func TestProxy_ForwardsXForwardedFor(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	var receivedXFF string
	var receivedProto string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		receivedXFF = r.Header.Get("X-Forwarded-For")
		receivedProto = r.Header.Get("X-Forwarded-Proto")
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		flusher.Flush()
	}))
	defer backend.Close()

	backendConfig := routing.Backend{URL: backend.URL}
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.Header.Set("X-Forwarded-For", "203.0.113.1")
	req.RemoteAddr = "127.0.0.1:12345"
	streamingReq := &protocol.Request{Stream: true}
	ctx := protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	assert.Contains(t, receivedXFF, "203.0.113.1", "existing XFF should be preserved")
	assert.Contains(t, receivedXFF, "127.0.0.1", "client IP should be appended to XFF")
	assert.Equal(t, "http", receivedProto, "X-Forwarded-Proto should be set")
}

func TestProxy_PreservesQueryString(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	var receivedQuery string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		receivedQuery = r.URL.RawQuery
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		flusher.Flush()
	}))
	defer backend.Close()

	backendConfig := routing.Backend{URL: backend.URL}
	req := httptest.NewRequest("POST", "/v1/chat/completions?foo=bar&baz=qux", nil)
	streamingReq := &protocol.Request{Stream: true}
	ctx := protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	assert.Equal(t, "foo=bar&baz=qux", receivedQuery, "query string should be preserved on upstream request")
}

func TestProxy_WriteErrorBreaksLoop(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		for i := 0; i < 100; i++ {
			w.Write([]byte("data: chunk\n\n"))
			flusher.Flush()
		}
	}))
	defer backend.Close()

	backendConfig := routing.Backend{URL: backend.URL}
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	streamingReq := &protocol.Request{Stream: true}
	ctx := protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := &errorAfterNWriter{maxBytes: 10}
	proxy.ServeHTTP(w, req, backendConfig)

	assert.True(t, w.writeCount > 0, "should have written some bytes before error")
}

type errorAfterNWriter struct {
	header     http.Header
	body       bytes.Buffer
	statusCode int
	maxBytes   int
	writeCount int
	written    bool
}

func (w *errorAfterNWriter) Header() http.Header {
	if w.header == nil {
		w.header = make(http.Header)
	}
	return w.header
}

func (w *errorAfterNWriter) WriteHeader(code int) {
	if !w.written {
		w.statusCode = code
		w.written = true
	}
}

func (w *errorAfterNWriter) Write(b []byte) (int, error) {
	w.writeCount += len(b)
	if w.writeCount > w.maxBytes {
		return 0, fmt.Errorf("write error: max bytes exceeded")
	}
	return w.body.Write(b)
}

func (w *errorAfterNWriter) Flush() {}

func TestProxy_StreamingUsageParsedEndToEnd(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)

		chunks := []string{
			`data: {"choices":[{"delta":{"content":"Hi"}}]}` + "\n\n",
			`data: {"choices":[{"delta":{"content":" there"}}]}` + "\n\n",
			`data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}` + "\n\n",
			`data: [DONE]` + "\n\n",
		}
		for _, chunk := range chunks {
			w.Write([]byte(chunk))
			flusher.Flush()
		}
	}))
	defer backend.Close()

	backendConfig := routing.Backend{URL: backend.URL}
	body := `{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-ns-aig-tenant-id", "tenant-001")
	streamingReq := &protocol.Request{Model: "test-model", Stream: true, Raw: []byte(body), Provider: protocol.ProviderOpenAI}
	ctx := protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	body2 := w.Body.String()
	assert.Contains(t, body2, "Hi")
	assert.Contains(t, body2, "there")
	assert.Contains(t, body2, "[DONE]")
}

func TestProxy_ReplacesModelNameInBody_NonStreaming(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	var receivedModel string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var parsed map[string]interface{}
		json.Unmarshal(body, &parsed)
		if m, ok := parsed["model"].(string); ok {
			receivedModel = m
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"ok": true}`))
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL:       backend.URL,
		ModelName: "qwen3-coder-30b",
	}

	body := `{"model":"tenant/netskope/model/qwen3-coder-30b","stream":false}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	parsedReq := &protocol.Request{Model: "tenant/netskope/model/qwen3-coder-30b", Stream: false, Raw: []byte(body)}
	ctx := protocol.SetRequestInContext(req.Context(), parsedReq)
	ctx = protocol.SetStreamingInContext(ctx, false)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "qwen3-coder-30b", receivedModel, "backend should receive bare model name")
}

func TestProxy_ReplacesModelNameInBody_Streaming(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	var receivedModel string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var parsed map[string]interface{}
		json.Unmarshal(body, &parsed)
		if m, ok := parsed["model"].(string); ok {
			receivedModel = m
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		flusher.Flush()
		io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL:       backend.URL,
		ModelName: "qwen3-coder-30b",
	}

	body := `{"model":"tenant/netskope/model/qwen3-coder-30b","stream":true}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	parsedReq := &protocol.Request{Model: "tenant/netskope/model/qwen3-coder-30b", Stream: true, Raw: []byte(body)}
	ctx := protocol.SetRequestInContext(req.Context(), parsedReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "qwen3-coder-30b", receivedModel, "backend should receive bare model name")
}

func TestProxy_ReplacesModelNameAndInjectsStreamOptions(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	var receivedBody map[string]interface{}
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &receivedBody)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		flusher.Flush()
		io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL:       backend.URL,
		ModelName: "qwen3-coder-30b",
	}

	body := `{"model":"tenant/netskope/model/qwen3-coder-30b","stream":true}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	parsedReq := &protocol.Request{Model: "tenant/netskope/model/qwen3-coder-30b", Stream: true, Raw: []byte(body)}
	ctx := protocol.SetRequestInContext(req.Context(), parsedReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "qwen3-coder-30b", receivedBody["model"], "backend should receive bare model name")
	streamOpts, ok := receivedBody["stream_options"].(map[string]interface{})
	require.True(t, ok, "stream_options should be injected")
	assert.Equal(t, true, streamOpts["include_usage"])
}

func TestProxy_SkipsStreamOptionsForAnthropic(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	var receivedBody map[string]interface{}
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &receivedBody)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		flusher.Flush()
		io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer backend.Close()

	backendConfig := routing.Backend{URL: backend.URL, ModelName: "test-model"}

	body := `{"model":"tenant/netskope/model/test-model","max_tokens":1024,"messages":[{"role":"user","content":"hi"}],"stream":true}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	parsedReq := &protocol.Request{Model: "tenant/netskope/model/test-model", Stream: true, Raw: []byte(body), Provider: protocol.ProviderAnthropic}
	ctx := protocol.SetRequestInContext(req.Context(), parsedReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)
	_, hasStreamOptions := receivedBody["stream_options"]
	assert.False(t, hasStreamOptions, "stream_options should NOT be injected for Anthropic provider")
}

func TestProxy_StillInjectsStreamOptionsForOpenAI(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	var receivedBody map[string]interface{}
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &receivedBody)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher := w.(http.Flusher)
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		flusher.Flush()
		io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer backend.Close()

	backendConfig := routing.Backend{URL: backend.URL, ModelName: "test-model"}

	body := `{"model":"tenant/netskope/model/test-model","max_tokens":1024,"messages":[{"role":"user","content":"hi"}],"stream":true}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	parsedReq := &protocol.Request{Model: "tenant/netskope/model/test-model", Stream: true, Raw: []byte(body), Provider: protocol.ProviderOpenAI}
	ctx := protocol.SetRequestInContext(req.Context(), parsedReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)
	streamOpts, ok := receivedBody["stream_options"].(map[string]interface{})
	require.True(t, ok, "stream_options should be injected for OpenAI provider")
	assert.Equal(t, true, streamOpts["include_usage"])
}

func TestProxy_NoModelNameReplacementWhenBackendModelNameEmpty(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	var receivedModel string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var parsed map[string]interface{}
		json.Unmarshal(body, &parsed)
		if m, ok := parsed["model"].(string); ok {
			receivedModel = m
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"ok": true}`))
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL: backend.URL,
	}

	body := `{"model":"tenant/netskope/model/qwen3-coder-30b","stream":false}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	parsedReq := &protocol.Request{Model: "tenant/netskope/model/qwen3-coder-30b", Stream: false, Raw: []byte(body)}
	ctx := protocol.SetRequestInContext(req.Context(), parsedReq)
	ctx = protocol.SetStreamingInContext(ctx, false)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "tenant/netskope/model/qwen3-coder-30b", receivedModel,
		"original model name should be preserved when Backend.ModelName is empty")
}

// TestProxy_ClientCancelDuringNonStreamingPrefill verifies that cancellation
// propagates through the httputil.ReverseProxy path (non-streaming). Existing
// cancel tests cover the serveStreaming path only; non-streaming uses a
// completely different code path in httputil.ReverseProxy.
//
// Scenario: client sends non-streaming request, backend begins prefill but
// hasn't produced first byte yet, client cancels. Expect: backend context
// cancelled, client_cancels_total incremented.
func TestProxy_ClientCancelDuringNonStreamingPrefill(t *testing.T) {
	metrics.ClientCancelsTotal.Reset()

	backendReceived := make(chan struct{})
	backendCancelled := make(chan struct{})

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(backendReceived)
		// Do NOT write anything — simulate a long prefill before first byte.
		select {
		case <-r.Context().Done():
			close(backendCancelled)
			return
		case <-time.After(3 * time.Second):
			// Should not reach — client cancels first
			w.WriteHeader(http.StatusOK)
		}
	}))
	defer backend.Close()

	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil).WithContext(ctx)
	req.Header.Set("x-ns-aig-tenant-id", "tenant-can002")
	parsedReq := &protocol.Request{Model: "test-model", Stream: false}
	ctx = protocol.SetRequestInContext(req.Context(), parsedReq)
	ctx = protocol.SetStreamingInContext(ctx, false)
	req = req.WithContext(ctx)

	proxy := NewProxy(zap.NewNop())
	done := make(chan struct{})
	go func() {
		w := httptest.NewRecorder()
		proxy.ServeHTTP(w, req, routing.Backend{URL: backend.URL})
		close(done)
	}()

	<-backendReceived
	// Small delay to make sure the request is fully in flight on both sides
	time.Sleep(50 * time.Millisecond)
	cancel()

	select {
	case <-backendCancelled:
		// Good — backend observed cancellation via context propagation
	case <-time.After(2 * time.Second):
		t.Fatal("backend did not observe cancellation on non-streaming path within 2s")
	}
	<-done

	got := testutil.ToFloat64(metrics.ClientCancelsTotal.WithLabelValues("tenant-can002", "test-model", "POST"))
	assert.Equal(t, float64(1), got, "client_cancels_total should be incremented")
}

// TestProxy_BifrostRegressionRepro_CancelPropagatesThroughHodorLikeChain
// reconstructs the topology that Bifrost is claimed to have failed in:
// client → intermediate reverse proxy (fake Hodor) → our router → backend.
// We prove that a client cancel at the outermost hop propagates through
// two proxies and reaches the vLLM backend.
//
// The fake Hodor uses httputil.ReverseProxy, which the design docs identify
// as having a streaming-cancel race. Even with that fragile middle layer,
// our router's serveStreaming poll must let cancel reach the backend.
//
// This is a gating test — if it fails, the entire premise of the project
// (that we solve Bifrost's cancel gap) is invalidated.
func TestProxy_BifrostRegressionRepro_CancelPropagatesThroughHodorLikeChain(t *testing.T) {
	vllmReceived := make(chan struct{})
	vllmCancelled := make(chan struct{})

	// Layer 3: fake vLLM streaming SSE
	vllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(vllmReceived)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		// Emit one chunk so the client-side stream is actually open
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		flusher.Flush()

		select {
		case <-r.Context().Done():
			close(vllmCancelled)
			return
		case <-time.After(5 * time.Second):
			return
		}
	}))
	defer vllm.Close()

	// Layer 2: our router (call proxy.ServeHTTP inside a plain HTTP handler
	// so we exercise the same code path production uses)
	router := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		proxy := NewProxy(zap.NewNop())
		parsedReq := &protocol.Request{Model: "test-model", Stream: true}
		ctx := protocol.SetRequestInContext(r.Context(), parsedReq)
		ctx = protocol.SetStreamingInContext(ctx, true)
		proxy.ServeHTTP(w, r.WithContext(ctx), routing.Backend{URL: vllm.URL})
	}))
	defer router.Close()

	// Layer 1: fake Hodor — a plain httputil.ReverseProxy forwarding to
	// the router. This is intentionally the stdlib proxy that the design
	// docs identify as fragile; the test proves cancel still propagates.
	routerURL, err := url.Parse(router.URL)
	require.NoError(t, err)
	hodor := httptest.NewServer(httputil.NewSingleHostReverseProxy(routerURL))
	defer hodor.Close()

	// Client hits Hodor, receives the first chunk, then cancels.
	ctx, cancel := context.WithCancel(context.Background())
	body := strings.NewReader(`{"model":"tenant/netskope/model/test-model","stream":true}`)
	clientReq, err := http.NewRequestWithContext(ctx, "POST", hodor.URL+"/v1/chat/completions", body)
	require.NoError(t, err)
	clientReq.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(clientReq)
	require.NoError(t, err)
	defer resp.Body.Close()

	<-vllmReceived

	// Read at least a few bytes so we know the first chunk crossed all hops
	buf := make([]byte, 128)
	n, _ := resp.Body.Read(buf)
	require.Greater(t, n, 0, "should have received at least one chunk before cancel")

	// Cancel from the outermost hop
	cancel()

	select {
	case <-vllmCancelled:
		// Success: cancel propagated Hodor → router → vLLM
	case <-time.After(10 * time.Second):
		t.Fatal("BIFROST REGRESSION: cancel did not propagate through Hodor→router→backend within 10s")
	}
}

// TestProxy_AnthropicStreamingCancellationDetected verifies that cancel
// detection works on the Anthropic streaming path. Existing cancel tests
// (TestProxy_ClientCancellationDetected etc.) exercise the OpenAI SSE path
// only; Anthropic uses a different content-type header, different SSE event
// shape, and skips stream_options injection (see commit b554eaa). None of
// those differences should affect cancel detection, but we prove it here.
func TestProxy_AnthropicStreamingCancellationDetected(t *testing.T) {
	metrics.ClientCancelsTotal.Reset()

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)

		// Anthropic-shape SSE: named events with structured data lines
		io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\"}\n\n")
		flusher.Flush()
		io.WriteString(w, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"hi\"}}\n\n")
		flusher.Flush()

		// Hold the stream open until cancel or timeout
		select {
		case <-r.Context().Done():
			return
		case <-time.After(5 * time.Second):
			return
		}
	}))
	defer backend.Close()

	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/v1/messages", nil).WithContext(ctx)
	req.Header.Set("x-ns-aig-tenant-id", "tenant-can006")
	parsedReq := &protocol.Request{
		Model:    "claude-anthropic-model",
		Stream:   true,
		Provider: protocol.ProviderAnthropic,
	}
	ctx = protocol.SetRequestInContext(req.Context(), parsedReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	proxy := NewProxy(zap.NewNop())
	done := make(chan struct{})
	go func() {
		w := httptest.NewRecorder()
		proxy.ServeHTTP(w, req, routing.Backend{URL: backend.URL})
		close(done)
	}()

	// Let some chunks flow
	time.Sleep(100 * time.Millisecond)
	cancel()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("proxy did not return after Anthropic client cancellation within 5s")
	}

	got := testutil.ToFloat64(metrics.ClientCancelsTotal.WithLabelValues("tenant-can006", "claude-anthropic-model", "POST"))
	assert.Equal(t, float64(1), got, "client_cancels_total should be incremented for Anthropic path")
}

func TestProxy_MassCancellation200Concurrent(t *testing.T) {
	metrics.ClientCancelsTotal.Reset()

	testCtx, testCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer testCancel()

	const numRequests = 200

	baselineGoroutines := runtime.NumGoroutine()

	logger := zap.NewNop()
	proxy := NewProxy(logger)

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n")
		flusher.Flush()
		select {
		case <-r.Context().Done():
			return
		case <-testCtx.Done():
			return
		}
	}))
	defer backend.Close()

	backendConfig := routing.Backend{
		URL:       backend.URL,
		Timeout:   3600 * time.Second,
		ModelName: "test-model",
		Engine:    engine.EngineVLLM,
	}

	cancels := make([]context.CancelFunc, numRequests)
	var wg sync.WaitGroup
	wg.Add(numRequests)

	for i := 0; i < numRequests; i++ {
		ctx, cancel := context.WithCancel(testCtx)
		cancels[i] = cancel
		req := httptest.NewRequest("POST", "/v1/chat/completions", nil).WithContext(ctx)
		req.Header.Set("x-ns-aig-tenant-id", "tenant-can005")
		streamingReq := &protocol.Request{Model: "test-model", Stream: true}
		reqCtx := protocol.SetRequestInContext(req.Context(), streamingReq)
		reqCtx = protocol.SetStreamingInContext(reqCtx, true)
		req = req.WithContext(reqCtx)

		go func() {
			defer wg.Done()
			w := httptest.NewRecorder()
			proxy.ServeHTTP(w, req, backendConfig)
		}()
	}

	time.Sleep(50 * time.Millisecond)

	for i := 0; i < numRequests; i++ {
		cancels[i]()
	}

	doneCh := make(chan struct{})
	go func() {
		wg.Wait()
		close(doneCh)
	}()

	select {
	case <-doneCh:
	case <-testCtx.Done():
		t.Fatal("goroutines did not finish within 30s timeout")
	}

	cancelCount := testutil.ToFloat64(metrics.ClientCancelsTotal.WithLabelValues("tenant-can005", "test-model", "POST"))
	assert.Equal(t, float64(numRequests), cancelCount,
		"all 200 cancellations should be detected and increment the metric")

	time.Sleep(2 * time.Second)

	finalGoroutines := runtime.NumGoroutine()
	leaked := finalGoroutines - baselineGoroutines
	assert.LessOrEqual(t, leaked, 5,
		"goroutine count should return near baseline after mass cancellation (baseline=%d, final=%d)",
		baselineGoroutines, finalGoroutines)
}

func TestProxy_ServeStreaming_UpstreamError(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	backend.Close()

	backendConfig := routing.Backend{
		URL:     backend.URL,
		Timeout: 5 * time.Second,
	}

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	streamingReq := &protocol.Request{Stream: true}
	ctx := protocol.SetRequestInContext(req.Context(), streamingReq)
	ctx = protocol.SetStreamingInContext(ctx, true)
	req = req.WithContext(ctx)

	w := httptest.NewRecorder()
	proxy.ServeHTTP(w, req, backendConfig)

	assert.Equal(t, http.StatusBadGateway, w.Code)
}

// TestProxy_ConcurrentNonStreaming_NoRace fires many concurrent
// non-streaming requests to the same backend URL. Before the fix, the
// cached *httputil.ReverseProxy had its ModifyResponse field mutated on
// every request, causing a data race detected by `go test -race`.
func TestProxy_ConcurrentNonStreaming_NoRace(t *testing.T) {
	logger := zap.NewNop()
	proxy := NewProxy(logger)

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"id":"test","choices":[{"message":{"content":"Hello"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}`))
	}))
	defer backend.Close()

	backendConfig := routing.Backend{URL: backend.URL}

	const numRequests = 50
	var wg sync.WaitGroup
	wg.Add(numRequests)

	for i := 0; i < numRequests; i++ {
		go func() {
			defer wg.Done()
			req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
			req.Header.Set("x-ns-aig-tenant-id", "tenant-test")
			nonStreamingReq := &protocol.Request{Model: "test-model", Stream: false}
			ctx := protocol.SetRequestInContext(req.Context(), nonStreamingReq)
			ctx = protocol.SetStreamingInContext(ctx, false)
			req = req.WithContext(ctx)

			w := httptest.NewRecorder()
			proxy.ServeHTTP(w, req, backendConfig)

			assert.Equal(t, http.StatusOK, w.Code)
		}()
	}

	wg.Wait()
}

