package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/guregodevo/hyperscalr/pool"
)

func TestABoxReportIsCountedOnceAndOnlyWhenItsHostSignedIt(t *testing.T) {
	dir := t.TempDir()
	old := poolDir
	poolDir = func() (string, error) { return dir, nil }
	t.Cleanup(func() { poolDir = old })

	start := func() *httptest.Server {
		l, err := openLedger()
		if err != nil {
			t.Fatal(err)
		}
		srv := pool.NewServer(pool.New(0, 0))
		srv.RequireKey(func(string) (string, bool) { return "", false }) // every API key is refused: a box needs none
		srv.TakeUsage(l)
		return httptest.NewServer(srv.API())
	}
	h := start()
	master, _ := usageMaster()
	post := func(h *httptest.Server, signer, body string) int {
		req, _ := http.NewRequest(http.MethodPost, h.URL+"/v1/usage", strings.NewReader(body))
		req.Header.Set(usageSignature, signUsage(hostUsageKey(master, signer), []byte(body)))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	a := `{"id":"c1","kid":"key_1","run":"r","model":"M","host":"box1","prompt_tokens":100,"completion_tokens":20,"finish_reason":"stop","started":1,"seconds":1.5}`
	b := `{"id":"c2","kid":"key_1","run":"r","model":"M","host":"box1","prompt_tokens":10,"completion_tokens":5,"finish_reason":"stop","started":2,"seconds":0.5}`
	for _, c := range []struct {
		name, signer, body string
		want               int
	}{
		{"a report its host signed", "box1", a, 200},
		{"the same report again", "box1", a, 200},
		{"a second report", "box1", b, 200},
		{"a report another box signed", "box2", `{"id":"c3","kid":"key_1","host":"box1","completion_tokens":999999}`, 401},
		{"box2 billing a key in its own name is its own report", "box2", `{"id":"c1","kid":"key_2","host":"box2","completion_tokens":7}`, 200},
		{"not a report", "box1", `{"id":"","host":"box1"}`, 400},
		{"negative tokens", "box1", `{"id":"c9","kid":"key_1","host":"box1","completion_tokens":-5}`, 400},
	} {
		if got := post(h, c.signer, c.body); got != c.want {
			t.Errorf("%s: %d, want %d", c.name, got, c.want)
		}
	}
	// A runtime built before the rename signs in the old header; its reports are kept.
	pre := `{"id":"c4","kid":"key_1","run":"r","model":"M","host":"box1","prompt_tokens":1,"completion_tokens":1,"finish_reason":"stop","started":3,"seconds":0.1}`
	req, _ := http.NewRequest(http.MethodPost, h.URL+"/v1/usage", strings.NewReader(pre))
	req.Header.Set(usageSignatureBeforeRename, signUsage(hostUsageKey(master, "box1"), []byte(pre)))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Errorf("a report signed in the old header: %d, want 200", resp.StatusCode)
	}
	h.Close()

	// The endpoint restarts: what was counted is still counted, and once.
	h = start()
	defer h.Close()
	if got := post(h, "box1", a); got != 200 {
		t.Fatalf("the first report after a restart: %d", got)
	}
	var out bytes.Buffer
	if err := usageCmd(nil, &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.Join(strings.Fields(out.String()), " "), "key_1 3 111 26 2.1") {
		t.Fatalf("hyperscalr usage:\n%s", out.String())
	}
	if b, _ := os.ReadFile(dir + "/usage.jsonl"); bytes.Count(b, []byte("\n")) != 4 {
		t.Fatalf("usage.jsonl holds %d lines, want 4", bytes.Count(b, []byte("\n")))
	}
	out.Reset()
	usageCmd([]string{"key", "box1"}, &out)
	if strings.TrimSpace(out.String()) != hostUsageKey(master, "box1") || hostUsageKey(master, "box1") == hostUsageKey(master, "box2") {
		t.Fatalf("usage key box1: %q", out.String())
	}
}
