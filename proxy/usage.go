package proxy

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/netskope/genai-router/internal/protocol"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

type UsageCollector struct {
	promptTokens     int
	completionTokens int
	cachedTokens     int
	firstTokenTime   time.Time
	tokenTimestamps  []time.Time
	requestStart     time.Time
	provider         protocol.ProviderType
}

func NewUsageCollector(requestStart time.Time, provider protocol.ProviderType) *UsageCollector {
	return &UsageCollector{
		requestStart: requestStart,
		provider:     provider,
	}
}

type promptTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type usageBlock struct {
	PromptTokens        int                  `json:"prompt_tokens"`
	CompletionTokens    int                  `json:"completion_tokens"`
	PromptTokensDetails *promptTokensDetails `json:"prompt_tokens_details"`
}

type chatCompletionResponse struct {
	Usage *usageBlock `json:"usage"`
}

type streamingChunk struct {
	Choices []json.RawMessage `json:"choices"`
	Usage   *usageBlock       `json:"usage"`
}

type streamingChoice struct {
	Delta struct {
		Content string `json:"content"`
	} `json:"delta"`
}

func (uc *UsageCollector) PromptTokens() int            { return uc.promptTokens }
func (uc *UsageCollector) CompletionTokens() int        { return uc.completionTokens }
func (uc *UsageCollector) CachedTokens() int            { return uc.cachedTokens }
func (uc *UsageCollector) FirstTokenTime() time.Time    { return uc.firstTokenTime }
func (uc *UsageCollector) TokenTimestamps() []time.Time { return uc.tokenTimestamps }

func (uc *UsageCollector) TTFT() float64 {
	if uc.firstTokenTime.IsZero() {
		return 0
	}
	return uc.firstTokenTime.Sub(uc.requestStart).Seconds()
}

func (uc *UsageCollector) AvgInterTokenLatency() float64 {
	if len(uc.tokenTimestamps) < 2 {
		return 0
	}
	var total time.Duration
	for i := 1; i < len(uc.tokenTimestamps); i++ {
		total += uc.tokenTimestamps[i].Sub(uc.tokenTimestamps[i-1])
	}
	return (total / time.Duration(len(uc.tokenTimestamps)-1)).Seconds()
}

func (uc *UsageCollector) recordToken() {
	now := time.Now()
	if uc.firstTokenTime.IsZero() {
		uc.firstTokenTime = now
	}
	uc.tokenTimestamps = append(uc.tokenTimestamps, now)
}

func parseNonStreamingUsage(body []byte) *usageBlock {
	var resp chatCompletionResponse
	if err := json.Unmarshal(body, &resp); err != nil {
		return nil
	}
	return resp.Usage
}

func modifyResponseForUsage(collector *UsageCollector) func(*http.Response) error {
	return func(resp *http.Response) error {
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return nil
		}
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			return nil
		}
		resp.Body.Close()

		if collector.provider == protocol.ProviderAnthropic {
			var response struct {
				Usage struct {
					InputTokens          int `json:"input_tokens"`
					OutputTokens         int `json:"output_tokens"`
					CacheReadInputTokens int `json:"cache_read_input_tokens"`
				} `json:"usage"`
			}
			if err := json.Unmarshal(body, &response); err == nil {
				collector.promptTokens = response.Usage.InputTokens
				collector.completionTokens = response.Usage.OutputTokens
				collector.cachedTokens = response.Usage.CacheReadInputTokens
			}
		} else {
			usage := parseNonStreamingUsage(body)
			if usage != nil {
				collector.promptTokens = usage.PromptTokens
				collector.completionTokens = usage.CompletionTokens
				if usage.PromptTokensDetails != nil {
					collector.cachedTokens = usage.PromptTokensDetails.CachedTokens
				}
			}
		}

		resp.Body = io.NopCloser(bytes.NewReader(body))
		resp.ContentLength = int64(len(body))
		return nil
	}
}

type sseUsageWriter struct {
	http.ResponseWriter
	collector *UsageCollector
	buf       bytes.Buffer
}

func newSSEUsageWriter(w http.ResponseWriter, collector *UsageCollector) *sseUsageWriter {
	return &sseUsageWriter{
		ResponseWriter: w,
		collector:      collector,
	}
}

func (s *sseUsageWriter) Write(b []byte) (int, error) {
	n, err := s.ResponseWriter.Write(b)
	if err != nil {
		return n, err
	}
	s.processChunk(b)
	return n, nil
}

func (s *sseUsageWriter) processChunk(data []byte) {
	s.buf.Write(data)
	for {
		line, err := s.buf.ReadString('\n')
		if err != nil {
			s.buf.WriteString(line)
			break
		}
		line = strings.TrimRight(line, "\r\n")
		if line == "" {
			continue
		}
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			continue
		}
		if s.collector.provider == protocol.ProviderAnthropic {
			s.parseAnthropicPayload(payload)
		} else {
			s.parseOpenAIPayload(payload)
		}
	}
}

func (s *sseUsageWriter) parseOpenAIPayload(payload string) {
	var chunk streamingChunk
	if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
		return
	}
	if chunk.Usage != nil {
		s.collector.promptTokens = chunk.Usage.PromptTokens
		s.collector.completionTokens = chunk.Usage.CompletionTokens
		if chunk.Usage.PromptTokensDetails != nil {
			s.collector.cachedTokens = chunk.Usage.PromptTokensDetails.CachedTokens
		}
	}
	for _, choiceRaw := range chunk.Choices {
		var choice streamingChoice
		if err := json.Unmarshal(choiceRaw, &choice); err != nil {
			continue
		}
		if choice.Delta.Content != "" {
			s.collector.recordToken()
		}
	}
}

func (s *sseUsageWriter) parseAnthropicPayload(payload string) {
	var event struct {
		Type    string `json:"type"`
		Message struct {
			Usage struct {
				InputTokens          int `json:"input_tokens"`
				OutputTokens         int `json:"output_tokens"`
				CacheReadInputTokens int `json:"cache_read_input_tokens"`
			} `json:"usage"`
		} `json:"message"`
		Delta struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"delta"`
		Usage struct {
			InputTokens          int `json:"input_tokens"`
			OutputTokens         int `json:"output_tokens"`
			CacheReadInputTokens int `json:"cache_read_input_tokens"`
		} `json:"usage"`
	}

	if err := json.Unmarshal([]byte(payload), &event); err != nil {
		return
	}

	switch event.Type {
	case "message_start":
		s.collector.promptTokens = event.Message.Usage.InputTokens
		s.collector.cachedTokens = event.Message.Usage.CacheReadInputTokens

	case "content_block_delta":
		if event.Delta.Type == "text_delta" && event.Delta.Text != "" {
			s.collector.recordToken()
		}

	case "message_delta":
		s.collector.completionTokens = event.Usage.OutputTokens
	}
}

func (s *sseUsageWriter) Flush() {
	if flusher, ok := s.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

func injectStreamOptions(raw []byte) ([]byte, error) {
	if !gjson.ValidBytes(raw) {
		return nil, fmt.Errorf("invalid json")
	}
	if gjson.GetBytes(raw, "stream_options").Exists() {
		return sjson.SetBytes(raw, "stream_options.include_usage", true)
	}
	return sjson.SetBytes(raw, "stream_options", map[string]bool{"include_usage": true})
}

func replaceModelName(raw []byte, bareName string) ([]byte, error) {
	if !gjson.ValidBytes(raw) {
		return nil, fmt.Errorf("invalid json")
	}
	return sjson.SetBytes(raw, "model", bareName)
}
