package proxy

import (
        "context"
        "fmt"
        "net/http"
        "net/http/httputil"
        "net/url"
        "sync"
        "time"

        "github.com/netskope/genai-router/internal/protocol"
        "github.com/netskope/genai-router/internal/routing"
        "go.uber.org/zap"
)

type Proxy struct {
        transports sync.Map
        logger     *zap.Logger
}

func NewProxy(logger *zap.Logger) *Proxy {
        return &Proxy{logger: logger}
}

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request, backend routing.Backend) {
        target, err := url.Parse(backend.URL)
        if err != nil {
                protocol.WriteInternalError(w, r, "Internal error")
                return
        }

        isStreaming := protocol.IsStreamingFromContext(r.Context())
        modelName := "unknown"
        tenantID := r.Header.Get("x-ns-aig-tenant-id")
        if req := protocol.GetRequestFromContext(r.Context()); req != nil {
                modelName = req.Model
        }

        if isStreaming {
                p.serveStreaming(w, r, backend, target)
        } else {
                cacheKey := fmt.Sprintf("%s:false", backend.URL)
                transport, _ := p.transports.LoadOrStore(cacheKey, p.createTransport(backend, false))
                proxy := httputil.NewSingleHostReverseProxy(target)
                proxy.Transport = transport.(*http.Transport)
                proxy.ServeHTTP(w, r)
        }

        if r.Context().Err() == context.Canceled {
                p.logger.Debug("client canceled request",
                        zap.String("model", modelName),
                        zap.String("backend", backend.URL),
                )
                _ = tenantID
        }
}

func (p *Proxy) createTransport(backend routing.Backend, isStreaming bool) *http.Transport {
        timeout := backend.Timeout
        if isStreaming && timeout > 30*time.Second {
                timeout = 30 * time.Second
        }
        return &http.Transport{
                MaxIdleConnsPerHost:   128,
                MaxConnsPerHost:       256,
                ResponseHeaderTimeout: timeout,
        }
}

// serveStreaming is the core of cancel propagation.
//
// httputil.ReverseProxy hangs indefinitely when a client disconnects during
// streaming: Write returns nil on a dead TCP connection, so the copy loop
// never exits. We replace it with an explicit context poll at the top of
// each loop iteration.
//
// On exit, defer resp.Body.Close() closes the upstream connection, which
// causes vLLM to abort generation and release GPU resources.
func (p *Proxy) serveStreaming(w http.ResponseWriter, r *http.Request, backend routing.Backend, target *url.URL) {
        upstreamReq, err := http.NewRequestWithContext(r.Context(), r.Method, target.String()+r.URL.Path, r.Body)
        if err != nil {
                protocol.WriteInternalError(w, r, "Internal error")
                return
        }
        upstreamReq.URL.RawQuery = r.URL.RawQuery
        upstreamReq.Host = target.Host
        upstreamReq.Header = r.Header.Clone()

        cacheKey := fmt.Sprintf("%s:true", backend.URL)
        transport, _ := p.transports.LoadOrStore(cacheKey, p.createTransport(backend, true))

        resp, err := transport.(*http.Transport).RoundTrip(upstreamReq)
        if err != nil {
                if r.Context().Err() == context.Canceled {
                        return
                }
                protocol.WriteBadGateway(w, r, "Bad Gateway")
                return
        }
        defer resp.Body.Close()

        for k, vs := range resp.Header {
                for _, v := range vs {
                        w.Header().Add(k, v)
                }
        }
        w.WriteHeader(resp.StatusCode)

        flusher, _ := w.(http.Flusher)
        buf := make([]byte, 4096)

        for {
                // This is the fix. Without this poll, the loop hangs on
                // a dead client because Write returns nil after TCP close.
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
