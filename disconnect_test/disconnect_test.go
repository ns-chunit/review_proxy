package disconnect_test

import (
	"bufio"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

// ============================================================================
// Behavioral tests: real http.Server, real TCP, proper HTTP chunked decoding.
//
// These tests document the observable behavior of Go's net/http under
// different client disconnect modes. They do NOT prove one approach is
// "correct" — they establish facts for a product-level discussion.
//
// Key findings (stable, reproducible on Go 1.26 / loopback):
//
//   ┌───────────────────┬─────────────────┬──────────────────────┐
//   │     Scenario      │ Context cancels │ Write errors          │
//   ├───────────────────┼─────────────────┼──────────────────────┤
//   │ Full-close        │ YES (~200µs)    │ YES (~5ms)            │
//   │ Half-close        │ YES (~100µs)    │ NO (3s+, never seen) │
//   └───────────────────┴─────────────────┴──────────────────────┘
//
// Implication: context-poll and write-error-only differ ONLY on
// half-close. On full-close both detect disconnect (context is faster).
// The choice is a product decision about half-close semantics.
// ============================================================================

// dialAndRequest dials a raw TCP connection, sends HTTP/1.1 GET,
// and returns the conn + parsed response (proper chunked decoding).
func dialAndRequest(t *testing.T, addr string) (net.Conn, *http.Response) {
	t.Helper()
	conn, err := net.Dial("tcp", addr)
	if err != nil {
		t.Fatalf("net.Dial: %v", err)
	}
	if _, err := fmt.Fprintf(conn, "GET / HTTP/1.1\r\nHost: %s\r\n\r\n", addr); err != nil {
		conn.Close()
		t.Fatalf("writing request: %v", err)
	}
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		conn.Close()
		t.Fatalf("http.ReadResponse: %v", err)
	}
	return conn, resp
}

// ---------------------------------------------------------------------------
// Test 1: Half-close — does r.Context() get cancelled?
//
// Reviewer: "a client sending FIN only means the client will no longer
// send data. It may only be a half-close. The client may still be waiting
// to receive data."
//
// FACT: Go's net/http DOES cancel r.Context() on half-close (~100µs).
// The reviewer's concern is technically valid — context poll WILL fire.
// ---------------------------------------------------------------------------

func TestHalfClose_DoesContextCancel(t *testing.T) {
	contextCancelled := make(chan struct{}, 1)
	handlerDone := make(chan struct{}, 1)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flusher := w.(http.Flusher)
		w.WriteHeader(http.StatusOK)
		flusher.Flush()

		go func() {
			<-r.Context().Done()
			contextCancelled <- struct{}{}
		}()

		for i := 0; i < 200; i++ {
			select {
			case <-r.Context().Done():
				handlerDone <- struct{}{}
				return
			default:
			}
			fmt.Fprintf(w, "data: chunk-%d\n\n", i)
			flusher.Flush()
			time.Sleep(20 * time.Millisecond)
		}
		handlerDone <- struct{}{}
	}))
	defer server.Close()

	conn, resp := dialAndRequest(t, server.Listener.Addr().String())
	defer conn.Close()

	buf := make([]byte, 1024)
	n, err := resp.Body.Read(buf)
	if err != nil || n == 0 {
		t.Fatalf("failed to read first chunk: n=%d err=%v", n, err)
	}

	tcpConn := conn.(*net.TCPConn)
	halfCloseTime := time.Now()
	tcpConn.CloseWrite()

	select {
	case <-contextCancelled:
		elapsed := time.Since(halfCloseTime)
		t.Logf("FACT: r.Context() cancelled %v after half-close", elapsed)
		t.Log("FACT: Half-close DOES cancel r.Context() — context poll fires on half-close")
	case <-handlerDone:
		t.Log("FACT: Handler finished without context cancellation — half-close does NOT trigger context poll")
	case <-time.After(5 * time.Second):
		t.Fatal("Handler hung 5s after half-close")
	}
}

// ---------------------------------------------------------------------------
// Test 2: Half-close — does Write error? (write-error-only behavior)
//
// Reviewer: "check the error from write operation... r.Context().Done()
// may not be required here."
//
// FACT: Write does NOT error on half-close (3s+). The write path stays
// open because the client is still reading. This means:
//   write-error-only → continues streaming on half-close
//   context-poll     → stops streaming on half-close
//
// This is a behavioral DIFFERENCE, not a bug in either approach.
// ---------------------------------------------------------------------------

func TestHalfClose_WriteOnlyLoop_Behavior(t *testing.T) {
	writeErrCh := make(chan error, 1)
	contextCancelCh := make(chan struct{}, 1)
	var contextCancelTime time.Time
	var writeErrTime time.Time
	var chunksWritten int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flusher := w.(http.Flusher)
		w.WriteHeader(http.StatusOK)
		flusher.Flush()

		go func() {
			<-r.Context().Done()
			contextCancelTime = time.Now()
			contextCancelCh <- struct{}{}
		}()

		// Write-only loop, NO context poll
		for i := 0; ; i++ {
			_, err := w.Write([]byte(fmt.Sprintf("data: chunk-%d\n\n", i)))
			if err != nil {
				writeErrTime = time.Now()
				writeErrCh <- err
				return
			}
			atomic.AddInt32(&chunksWritten, 1)
			flusher.Flush()
			time.Sleep(10 * time.Millisecond)
		}
	}))
	defer server.Close()

	conn, resp := dialAndRequest(t, server.Listener.Addr().String())
	defer conn.Close()

	buf := make([]byte, 1024)
	n, err := resp.Body.Read(buf)
	if err != nil || n == 0 {
		t.Fatalf("failed to read first chunk: n=%d err=%v", n, err)
	}

	tcpConn := conn.(*net.TCPConn)
	halfCloseTime := time.Now()
	tcpConn.CloseWrite()

	var wErr error
	var ctxCancelled bool

	select {
	case err := <-writeErrCh:
		wErr = err
		t.Logf("Write errored %v after half-close: %v", writeErrTime.Sub(halfCloseTime), err)
	case <-contextCancelCh:
		ctxCancelled = true
		t.Logf("Context cancelled %v after half-close", contextCancelTime.Sub(halfCloseTime))
	case <-time.After(5 * time.Second):
		t.Fatal("Neither Write error nor context cancel within 5s of half-close")
	}

	if ctxCancelled && wErr == nil {
		select {
		case err := <-writeErrCh:
			wErr = err
			t.Logf("Write eventually errored %v after half-close: %v",
				writeErrTime.Sub(halfCloseTime), err)
		case <-time.After(3 * time.Second):
			t.Log("FACT: Write did NOT error within 3s after half-close (write path still open)")
		}
	}

	chunks := atomic.LoadInt32(&chunksWritten)
	t.Logf("Total chunks written: %d", chunks)

	if wErr == nil {
		t.Log("FACT: Write does NOT error on half-close — write-error-only keeps streaming")
	} else {
		t.Log("FACT: Write DOES error on half-close — both approaches stop streaming")
	}
}

// ---------------------------------------------------------------------------
// Test 3: Full-close — timing: Write error vs Context cancel
//
// FACT: On full-close (normal disconnect), both signals fire.
// Context cancels ~200µs, Write errors ~5ms. Context is ~25x faster.
// ---------------------------------------------------------------------------

func TestFullClose_Timing_WriteErrorVsContextCancel(t *testing.T) {
	var writeErrTime time.Time
	var contextCancelTime time.Time
	writeErrCh := make(chan error, 1)
	contextCancelCh := make(chan struct{}, 1)
	var writeErrReported int32

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flusher := w.(http.Flusher)
		w.WriteHeader(http.StatusOK)
		flusher.Flush()

		go func() {
			<-r.Context().Done()
			contextCancelTime = time.Now()
			contextCancelCh <- struct{}{}
		}()

		for i := 0; ; i++ {
			_, err := w.Write([]byte(fmt.Sprintf("data: chunk-%d\n\n", i)))
			if err != nil {
				if atomic.CompareAndSwapInt32(&writeErrReported, 0, 1) {
					writeErrTime = time.Now()
					writeErrCh <- err
				}
				return
			}
			flusher.Flush()
			time.Sleep(1 * time.Millisecond)
		}
	}))
	defer server.Close()

	conn, resp := dialAndRequest(t, server.Listener.Addr().String())

	buf := make([]byte, 1024)
	n, err := resp.Body.Read(buf)
	if err != nil || n == 0 {
		conn.Close()
		t.Fatalf("failed to read first chunk: n=%d err=%v", n, err)
	}

	closeTime := time.Now()
	conn.Close()

	var ctxCancelled bool
	var wErr error

	select {
	case <-contextCancelCh:
		ctxCancelled = true
		t.Logf("FACT: Context cancelled after %v", contextCancelTime.Sub(closeTime))
	case <-time.After(3 * time.Second):
		t.Log("Context did NOT cancel within 3s")
	}

	select {
	case err := <-writeErrCh:
		wErr = err
		t.Logf("FACT: Write errored after %v: %v", writeErrTime.Sub(closeTime), err)
	case <-time.After(3 * time.Second):
		t.Log("FACT: Write did NOT error within 3s")
	}

	if !ctxCancelled && wErr == nil {
		t.Fatal("Neither context cancel nor Write error within 3s — unexpected")
	}

	if ctxCancelled && wErr == nil {
		t.Log("FACT: Context cancelled but Write never errored within 3s")
	} else if ctxCancelled && wErr != nil {
		if contextCancelTime.Before(writeErrTime) {
			t.Logf("FACT: Context cancelled BEFORE Write errored (by %v)",
				writeErrTime.Sub(contextCancelTime))
		} else {
			t.Logf("FACT: Write errored BEFORE context cancelled (by %v)",
				contextCancelTime.Sub(writeErrTime))
		}
	} else if !ctxCancelled && wErr != nil {
		t.Log("FACT: Write errored but context did not cancel within 3s")
	}
}

// ---------------------------------------------------------------------------
// Test 4: Full-close WITH context poll — exits promptly
// ---------------------------------------------------------------------------

func TestFullClose_WithContextPoll_ExitsPromptly(t *testing.T) {
	handlerDone := make(chan struct{}, 1)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flusher := w.(http.Flusher)
		w.WriteHeader(http.StatusOK)
		flusher.Flush()

		for i := 0; ; i++ {
			select {
			case <-r.Context().Done():
				handlerDone <- struct{}{}
				return
			default:
			}

			_, err := w.Write([]byte(fmt.Sprintf("data: chunk-%d\n\n", i)))
			if err != nil {
				handlerDone <- struct{}{}
				return
			}
			flusher.Flush()
			time.Sleep(1 * time.Millisecond)
		}
	}))
	defer server.Close()

	conn, resp := dialAndRequest(t, server.Listener.Addr().String())

	buf := make([]byte, 1024)
	n, err := resp.Body.Read(buf)
	if err != nil || n == 0 {
		conn.Close()
		t.Fatalf("failed to read first chunk: n=%d err=%v", n, err)
	}

	closeTime := time.Now()
	conn.Close()

	select {
	case <-handlerDone:
		elapsed := time.Since(closeTime)
		t.Logf("FACT: Handler returned %v after full-close (with context poll)", elapsed)
		if elapsed > 500*time.Millisecond {
			t.Errorf("Handler took %v to exit (expected <500ms)", elapsed)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Handler hung 5s — context poll should have caught it")
	}
}
