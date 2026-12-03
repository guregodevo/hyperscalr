package pool

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func limitedPool(t *testing.T, l Limits, memdoorllm http.HandlerFunc) (*Server, *httptest.Server, *time.Time) {
	t.Helper()
	up := httptest.NewServer(memdoorllm)
	t.Cleanup(up.Close)
	s := NewServer(New(0, 0))
	now := time.Unix(1_800_000_000, 0)
	s.now = func() time.Time { return now }
	s.ring.Add(Member{ID: "b", Endpoint: up.URL})
	s.RequireKey(func(k string) (string, bool) { return "id-" + k, k == "alice" || k == "bob" })
	s.Limit(l)
	h := httptest.NewServer(s.API())
	t.Cleanup(h.Close)
	return s, h, &now
}

func post(t *testing.T, url, key, run string) *http.Response {
	t.Helper()
	req, _ := http.NewRequest(http.MethodPost, url, strings.NewReader("{}"))
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set(HeaderRun, run)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	return resp
}

func TestAKeyPastItsRateGets429AndAnotherKeyIsNotHeldBack(t *testing.T) {
	_, h, now := limitedPool(t, Limits{PerMinute: 3}, func(w http.ResponseWriter, r *http.Request) {})
	chat := h.URL + "/v1/chat/completions"
	for i := 0; i < 3; i++ {
		if resp := post(t, chat, "alice", "r"); resp.StatusCode != 200 {
			t.Fatalf("call %d: %d", i, resp.StatusCode)
		}
	}
	resp := post(t, chat, "alice", "r")
	if resp.StatusCode != http.StatusTooManyRequests || resp.Header.Get("Retry-After") == "" {
		t.Fatalf("the 4th call in a minute: %d, Retry-After %q", resp.StatusCode, resp.Header.Get("Retry-After"))
	}
	if resp := post(t, chat, "bob", "r"); resp.StatusCode != 200 {
		t.Fatalf("another key: %d", resp.StatusCode)
	}
	if resp := post(t, h.URL+"/v1/run/done?run=r", "alice", "r"); resp.StatusCode != 200 {
		t.Fatalf("run/done at the limit: %d, want 200", resp.StatusCode)
	}
	*now = now.Add(21 * time.Second) // one call's worth at 3 a minute
	if resp := post(t, chat, "alice", "r"); resp.StatusCode != 200 {
		t.Fatalf("after 21 s: %d", resp.StatusCode)
	}
	if resp := post(t, chat, "alice", "r"); resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("and the next one: %d, want 429", resp.StatusCode)
	}
}

func TestAKeyPastItsCallsInFlightGets429UntilOneEnds(t *testing.T) {
	release := make(chan struct{})
	started := make(chan struct{}, 4)
	_, h, _ := limitedPool(t, Limits{Concurrent: 2}, func(w http.ResponseWriter, r *http.Request) {
		started <- struct{}{}
		<-release
	})
	chat := h.URL + "/v1/chat/completions"
	done := make(chan int, 2)
	for i := 0; i < 2; i++ {
		go func() { done <- post(t, chat, "alice", "r").StatusCode }()
		<-started
	}
	if resp := post(t, chat, "alice", "r"); resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("a third call in flight: %d, want 429", resp.StatusCode)
	}
	close(release)
	if a, b := <-done, <-done; a != 200 || b != 200 {
		t.Fatalf("the two calls in flight: %d %d", a, b)
	}
	if resp := post(t, chat, "alice", "r"); resp.StatusCode != 200 {
		t.Fatalf("after they ended: %d", resp.StatusCode)
	}
}
