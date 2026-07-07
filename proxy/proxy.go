package proxy

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/netskope/genai-router/internal/metrics"
	"github.com/netskope/genai-router/internal/protocol"
	"github.com/netskope/genai-router/internal/routing"
	"go.uber.org/zap"
)

// Proxy wraps httputil.ReverseProxy with transport caching
type Proxy struct {
	transports sync.Map // key: "backendURL:streaming=<bool>" → value: *http.Transport
	logger     *zap.Logger
	bufferPool httputil.BufferPool
}

// NewProxy creates a proxy handler
func NewProxy(logger *zap.Logger) *Proxy {
	return &Proxy{
		logger:     logger,
		bufferPool: &reverseProxyBufferPool{},
	}
}

// ServeHTTP forwards request to backend
func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request, backend routing.Backend) {
	// Parse backend URL
	target, err := url.Parse(backend.URL)
	if err != nil {
		p.logger.Error("invalid backend URL",
			zap.String("url", backend.URL),
			zap.Error(err),
		)
		protocol.WriteInternalError(w, r, "Internal error")
		return
	}

	// Read streaming flag from context (stamped by StreamingDetectionMiddleware)
	isStreaming := protocol.IsStreamingFromContext(r.Context())

	// Record upstream metrics
	start := time.Now()
	modelName := "unknown"
	tenantID := r.Header.Get("x-ns-aig-tenant-id")
	provider := protocol.ProviderOpenAI
	if req := protocol.GetRequestFromContext(r.Context()); req != nil {
		modelName = req.Model
		provider = req.Provider
	}

	// Track active requests
	metrics.ActiveRequestsInc(r.Method)
	defer metrics.ActiveRequestsDec(r.Method)

	collector := NewUsageCollector(start, provider)

	if req := protocol.GetRequestFromContext(r.Context()); req != nil && len(req.Raw) > 0 && backend.ModelName != "" {
		if modified, err := replaceModelName(req.Raw, backend.ModelName); err == nil {
			req.Raw = modified
			r.Body = io.NopCloser(bytes.NewReader(modified))
			r.ContentLength = int64(len(modified))
		} else {
			p.logger.Warn("failed to replace model name", zap.Error(err))
		}
	}

	var proxy *httputil.ReverseProxy
	if !isStreaming {
		transportKey := fmt.Sprintf("%s:streaming=false", backend.URL)
		transport, ok := p.transports.Load(transportKey)
		if !ok {
			transport, _ = p.transports.LoadOrStore(transportKey, p.createTransport(backend, false))
		}

		proxy = httputil.NewSingleHostReverseProxy(target)
		proxy.BufferPool = p.bufferPool
		proxy.Transport = transport.(*http.Transport)
		proxy.ModifyResponse = modifyResponseForUsage(collector)
		proxy.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
			p.logger.Error("proxy error", zap.Error(err))
			protocol.WriteBadGateway(w, r, "Bad Gateway")
		}
	}

	if isStreaming {
		req := protocol.GetRequestFromContext(r.Context())
		if req == nil || len(req.Raw) == 0 || req.Provider == protocol.ProviderAnthropic {
			// Anthropic always includes usage in the final message_delta event
			// — no need to inject stream_options (an OpenAI-specific field)
		} else if modified, err := injectStreamOptions(req.Raw); err == nil {
			req.Raw = modified
			r.Body = io.NopCloser(bytes.NewReader(modified))
			r.ContentLength = int64(len(modified))
		} else {
			p.logger.Warn("failed to inject stream_options", zap.Error(err))
		}
	}

	// Wrap response writer to capture status code
	var wrapped http.ResponseWriter
	if isStreaming {
		sseWriter := newSSEUsageWriter(w, collector)
		wrapped = &upstreamResponseWriter{
			ResponseWriter: sseWriter,
			statusCode:     http.StatusOK,
		}
	} else {
		wrapped = &upstreamResponseWriter{
			ResponseWriter: w,
			statusCode:     http.StatusOK,
		}
	}

	// Forward request
	if ce := p.logger.Check(zap.InfoLevel, "forwarding request"); ce != nil {
		ce.Write(
			zap.String("backend", backend.URL),
			zap.String("path", r.URL.Path),
			zap.String("model", modelName),
			zap.Bool("streaming", isStreaming),
		)
	}

	// TODO(Phase2): Add response protocol converter here
	// When supporting non-OpenAI clients (e.g. Anthropic), convert
	// vLLM's OpenAI-format response to the client's expected format
	if isStreaming {
		p.serveStreaming(wrapped, r, backend, target)
	} else {
		proxy.ServeHTTP(wrapped, r)
	}

	// Detect client cancellation (not a backend failure, so it must not
	// trigger circuit breaker failure counting when that is added later).
	if r.Context().Err() == context.Canceled {
		if ce := p.logger.Check(zap.DebugLevel, "client canceled request"); ce != nil {
			ce.Write(
				zap.String("model", modelName),
				zap.String("backend", backend.URL),
			)
		}
		metrics.RecordClientCancel(modelName, r.Method, tenantID)
		return
	}

	// Record upstream metrics
	duration := time.Since(start).Seconds()
	metricsProvider := string(backend.Engine)

	statusCode := http.StatusOK
	if uw, ok := wrapped.(*upstreamResponseWriter); ok {
		statusCode = uw.statusCode
	}

	metrics.RecordUpstreamRequest(
		metricsProvider,
		modelName,
		r.Method,
		tenantID,
		duration,
		statusCode,
		collector.PromptTokens(),
		collector.CompletionTokens(),
	)

	if collector.CachedTokens() > 0 {
		metrics.RecordCachedPromptTokens(tenantID, modelName, r.Method, collector.CachedTokens())
	}

	if isStreaming {
		ttft := collector.TTFT()
		if ttft > 0 {
			metrics.RecordFirstTokenLatency(metricsProvider, modelName, r.Method, tenantID, ttft)
		}
		avgITL := collector.AvgInterTokenLatency()
		if avgITL > 0 {
			metrics.RecordInterTokenLatency(metricsProvider, modelName, r.Method, tenantID, avgITL)
		}
	}

	if ce := p.logger.Check(zap.InfoLevel, "upstream request completed"); ce != nil {
		ce.Write(
			zap.String("model", modelName),
			zap.Int("status", statusCode),
			zap.Float64("duration_seconds", duration),
			zap.Int("prompt_tokens", collector.PromptTokens()),
			zap.Int("completion_tokens", collector.CompletionTokens()),
		)
	}

	if usage := protocol.GetTokenUsageFromContext(r.Context()); usage != nil {
		usage.PromptTokens = collector.PromptTokens()
		usage.CompletionTokens = collector.CompletionTokens()
	}
}

// upstreamResponseWriter wraps http.ResponseWriter to capture status code
type upstreamResponseWriter struct {
	http.ResponseWriter
	statusCode int
	written    bool
}

func (w *upstreamResponseWriter) WriteHeader(code int) {
	if !w.written {
		w.statusCode = code
		w.written = true
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *upstreamResponseWriter) Write(b []byte) (int, error) {
	if !w.written {
		w.written = true
	}
	return w.ResponseWriter.Write(b)
}

func (w *upstreamResponseWriter) Flush() {
	if flusher, ok := w.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

// createTransport creates a new HTTP transport with connection pooling
func (p *Proxy) createTransport(backend routing.Backend, isStreaming bool) *http.Transport {
	// Streaming requests: 30s timeout for first chunk
	// Non-streaming requests: use backend timeout (default 3600s from CRD)
	timeout := backend.Timeout
	if isStreaming && timeout > 30*time.Second {
		// For streaming, we only wait 30s for the first chunk (headers)
		// After that, the connection can stay open as long as chunks keep flowing
		timeout = 30 * time.Second
	}

	return &http.Transport{
		MaxIdleConnsPerHost:   4096,
		MaxConnsPerHost:       4096,
		ResponseHeaderTimeout: timeout,          // Streaming: 30s, Non-streaming: backend.Timeout
		IdleConnTimeout:       90 * time.Second, // Close idle connections after 90s
	}
}

// serveStreaming manually proxies a streaming request so that client
// disconnection is detected promptly. httputil.ReverseProxy does not
// reliably surface client cancellation during streaming because
// ResponseWriter.Write may not return an error after the client closes.
//
// Why the select { default: } poll is necessary:
// NewRequestWithContext binds the upstream request to the client context,
// so a client cancel tears down the upstream connection and the next
// resp.Body.Read unblocks. But there is a race: between the client TCP-RST
// and Transport detecting it, Read may return n > 0, err = nil (a chunk
// already buffered from vLLM). On the next loop iteration without the
// explicit context poll, we dispatch another Read + Write to a dead client.
// ResponseWriter.Write to a closed connection frequently returns nil —
// the TCP RST hasn't surfaced yet and net/http buffers swallow it. This is
// exactly httputil.ReverseProxy's copyResponse shape; empirical testing
// shows it hangs indefinitely on streaming. The explicit context poll
// short-circuits within one buffer cycle (≤4KB / chunk rate, typically <50ms).
//
// Buffer size: 4KB is intentional. SSE chunks are 200-800B, so 4KB holds
// 5-20 events and the cancel poll interval stays ≤50ms. Increasing to 32KB
// would 8x the cancel detection latency.
//
// vLLM assumption: SSE responses do not use HTTP trailers. If a future
// backend adds trailers, the hop-by-hop strip handles "Trailer" headers
// but trailer content itself is not forwarded.
func (p *Proxy) serveStreaming(w http.ResponseWriter, r *http.Request, backend routing.Backend, target *url.URL) {
	upstreamReq, err := http.NewRequestWithContext(r.Context(), r.Method, target.String()+r.URL.Path, r.Body)
	if err != nil {
		p.logger.Error("failed to create upstream request", zap.Error(err))
		protocol.WriteInternalError(w, r, "Internal error")
		return
	}

	upstreamReq.URL.RawQuery = r.URL.RawQuery
	upstreamReq.Host = target.Host
	upstreamReq.Header = r.Header.Clone()
	stripHopByHop(upstreamReq.Header)

	if clientIP, _, err := net.SplitHostPort(r.RemoteAddr); err == nil {
		prior := upstreamReq.Header.Get("X-Forwarded-For")
		if prior != "" {
			upstreamReq.Header.Set("X-Forwarded-For", prior+", "+clientIP)
		} else {
			upstreamReq.Header.Set("X-Forwarded-For", clientIP)
		}
	}
	if r.TLS != nil {
		upstreamReq.Header.Set("X-Forwarded-Proto", "https")
	} else {
		upstreamReq.Header.Set("X-Forwarded-Proto", "http")
	}

	cacheKey := fmt.Sprintf("%s:streaming=true", backend.URL)
	transport, ok := p.transports.Load(cacheKey)
	if !ok {
		transport, _ = p.transports.LoadOrStore(cacheKey, p.createTransport(backend, true))
	}

	resp, err := transport.(*http.Transport).RoundTrip(upstreamReq)
	if err != nil {
		if r.Context().Err() == context.Canceled {
			return
		}
		p.logger.Error("upstream request failed",
			zap.String("backend", backend.URL),
			zap.Error(err),
		)
		protocol.WriteBadGateway(w, r, "Bad Gateway")
		return
	}
	defer resp.Body.Close()

	for k, vs := range resp.Header {
		for _, v := range vs {
			w.Header().Add(k, v)
		}
	}
	stripHopByHop(w.Header())
	w.WriteHeader(resp.StatusCode)

	flusher, _ := w.(http.Flusher)

	bufPtr := bufPool.Get().(*[]byte)
	defer bufPool.Put(bufPtr)
	buf := *bufPtr

	for {
		select {
		case <-r.Context().Done():
			return
		default:
		}

		n, err := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			return
		}
	}
}

var bufPool = sync.Pool{
	New: func() interface{} {
		b := make([]byte, 4096)
		return &b
	},
}

var reverseProxyBufPool = &sync.Pool{
	New: func() interface{} {
		b := make([]byte, 32*1024)
		return &b
	},
}

type reverseProxyBufferPool struct{}

func (p *reverseProxyBufferPool) Get() []byte {
	bp := reverseProxyBufPool.Get().(*[]byte)
	return *bp
}

func (p *reverseProxyBufferPool) Put(buf []byte) {
	bp := &buf
	reverseProxyBufPool.Put(bp)
}

var hopByHopHeaders = []string{
	"Connection",
	"Keep-Alive",
	"Proxy-Authenticate",
	"Proxy-Authorization",
	"Te",
	"Trailer",
	"Transfer-Encoding",
	"Upgrade",
}

func stripHopByHop(h http.Header) {
	if conn := h.Get("Connection"); conn != "" {
		for _, tok := range strings.Split(conn, ",") {
			h.Del(strings.TrimSpace(tok))
		}
	}
	for _, k := range hopByHopHeaders {
		h.Del(k)
	}
}
