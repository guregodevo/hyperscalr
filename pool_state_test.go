package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/guregodevo/hyperscalr/pool"
)

// A POOL RESTARTED MID-RUN: the run in flight keeps its box, a box gone
// from vast.ai is dropped and its run is placed again.
func TestARestartedPoolKeepsItsBoxesAndRuns(t *testing.T) {
	dir := t.TempDir()
	old := poolDir
	poolDir = func() (string, error) { return dir, nil }
	t.Cleanup(func() { poolDir = old })
	memdoorllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "ok") }))
	defer memdoorllm.Close()
	alive := map[int64]bool{101: true, 102: true, 103: true}
	ids := func(context.Context) (map[int64]bool, error) { return alive, nil }

	start := func() (*pool.Server, *httptest.Server, string) {
		srv := pool.NewServer(pool.New(0, 0))
		srv.Pack()
		var out bytes.Buffer
		if err := keepRing(context.Background(), srv, ids, &out); err != nil {
			t.Fatal(err)
		}
		return srv, httptest.NewServer(srv.Handler()), out.String()
	}
	call := func(h *httptest.Server, path, run string) {
		req, _ := http.NewRequest(http.MethodPost, h.URL+path, strings.NewReader("{}"))
		req.Header.Set(pool.HeaderRun, run)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("%s %s: %d", path, run, resp.StatusCode)
		}
	}
	where := func(h *httptest.Server) map[string]string {
		st, err := fetchRing(context.Background(), h.URL)
		if err != nil {
			t.Fatal(err)
		}
		m := map[string]string{}
		for _, raw := range st.Runs {
			a := string(raw)
			run := a[strings.Index(a, `"run":"`)+7:]
			box := a[strings.Index(a, `"member":"`)+10:]
			m[run[:strings.Index(run, `"`)]] = box[:strings.Index(box, `"`)]
		}
		return m
	}

	_, h, _ := start()
	for _, id := range []string{"101", "102", "103"} {
		resp, _ := http.Post(h.URL+"/add", "application/json", strings.NewReader(`{"id":"`+id+`","endpoint":"`+memdoorllm.URL+`","slots":1}`))
		resp.Body.Close()
	}
	for _, run := range []string{"a", "b", "c"} {
		call(h, "/v1/chat/completions", run)
	}
	call(h, "/v1/run/done?run=c", "c")
	before := where(h)
	if len(before) != 2 {
		t.Fatalf("runs before the restart: %v", before)
	}
	h.Close()

	delete(alive, int64(mustAtoi(t, before["b"]))) // b's box is destroyed while the pool is down
	_, h, said := start()
	defer h.Close()
	if !strings.Contains(said, "instance "+before["b"]+" is gone") || !strings.Contains(said, "2 boxes, 2 runs") {
		t.Fatalf("the restart said:\n%s", said)
	}
	after := where(h)
	if after["a"] != before["a"] {
		t.Fatalf("run a was on %s and is on %s after the restart", before["a"], after["a"])
	}
	if _, ok := after["b"]; ok {
		t.Fatalf("run b is still on its destroyed box: %v", after)
	}
	call(h, "/v1/chat/completions", "a")
	call(h, "/v1/chat/completions", "b")
	after = where(h)
	if after["a"] != before["a"] || after["b"] == before["b"] || after["b"] == "" {
		t.Fatalf("after the next calls: %v (before: %v)", after, before)
	}
}

func mustAtoi(t *testing.T, s string) int {
	t.Helper()
	n := 0
	for _, c := range s {
		if c < '0' || c > '9' {
			t.Fatalf("%q is not a number", s)
		}
		n = n*10 + int(c-'0')
	}
	return n
}

func TestARestartWithVastDownKeepsEveryBox(t *testing.T) {
	dir := t.TempDir()
	old := poolDir
	poolDir = func() (string, error) { return dir, nil }
	t.Cleanup(func() { poolDir = old })
	first := pool.NewServer(pool.New(0, 0))
	keepRing(context.Background(), first, func(context.Context) (map[int64]bool, error) { return nil, nil }, io.Discard)
	h := httptest.NewServer(first.Handler())
	resp, _ := http.Post(h.URL+"/add", "application/json", strings.NewReader(`{"id":"101","endpoint":"http://x"}`))
	resp.Body.Close()
	h.Close()

	again := pool.NewServer(pool.New(0, 0))
	var out bytes.Buffer
	down := func(context.Context) (map[int64]bool, error) { return map[int64]bool{}, errors.New("no route") }
	if err := keepRing(context.Background(), again, down, &out); err != nil {
		t.Fatal(err)
	}
	h = httptest.NewServer(again.Handler())
	defer h.Close()
	st, _ := fetchRing(context.Background(), h.URL)
	if len(st.Members) != 1 || !strings.Contains(out.String(), "every box") {
		t.Fatalf("members %+v, said %q", st.Members, out.String())
	}
}
