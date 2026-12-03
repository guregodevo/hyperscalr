package main

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/guregodevo/hyperscalr/pool"
)

func TestAPIKeys(t *testing.T) {
	dir := t.TempDir()
	old := poolDir
	poolDir = func() (string, error) { return dir, nil }
	t.Cleanup(func() { poolDir = old })

	var seenAuth string
	memdoorllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenAuth = r.Header.Get("Authorization")
		io.WriteString(w, "ok")
	}))
	defer memdoorllm.Close()
	ring := pool.New(0, 0)
	ring.Add(pool.Member{ID: "b", Endpoint: memdoorllm.URL})
	srv := pool.NewServer(ring)
	keys, err := openKeyring() // the pool starts before any key exists
	if err != nil {
		t.Fatal(err)
	}
	srv.RequireKey(keys.check)
	api := httptest.NewServer(srv.API())
	defer api.Close()
	call := func(auth, run string) int {
		req, _ := http.NewRequest(http.MethodPost, api.URL+"/v1/chat/completions", strings.NewReader("{}"))
		if auth != "" {
			req.Header.Set("Authorization", auth)
		}
		req.Header.Set(pool.HeaderRun, run)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}

	var out bytes.Buffer
	if err := apikeyCmd([]string{"add", "alice"}, &out); err != nil {
		t.Fatal(err)
	}
	key, rest, _ := strings.Cut(out.String(), "\n")
	id, _, _ := strings.Cut(rest, " ")
	if !strings.HasPrefix(key, apiKeyPrefix) || len(key) != len(apiKeyPrefix)+48 || !strings.HasPrefix(id, "key_") {
		t.Fatalf("apikey add printed %q", out.String())
	}
	p, _ := keysPath()
	if b, _ := os.ReadFile(p); bytes.Contains(b, []byte(key)) {
		t.Fatal("the key itself is in the file")
	}
	if st, _ := os.Stat(p); st.Mode().Perm() != 0o600 {
		t.Fatalf("the keys file is %v, want 0600", st.Mode().Perm())
	}

	for _, c := range []struct {
		name, auth string
		want       int
	}{
		{"no key", "", 401},
		{"a wrong key", "Bearer " + apiKeyPrefix + strings.Repeat("0", 48), 401},
		{"the key's id", "Bearer " + id, 401},
		{"not a bearer", key, 401},
		{"the key", "Bearer " + key, 200},
	} {
		if got := call(c.auth, "r1"); got != c.want {
			t.Errorf("%s: %d, want %d", c.name, got, c.want)
		}
	}
	if seenAuth != "" {
		t.Errorf("the box saw Authorization %q: the client's key must stop at the endpoint", seenAuth)
	}
	if runs := ring.Runs(); len(runs) != 1 || runs[0].Run != id+"/r1" {
		t.Errorf("runs %+v: want the one accepted run, under its key", runs)
	}

	out.Reset()
	if err := apikeyCmd([]string{"revoke", id}, &out); err != nil {
		t.Fatal(err)
	}
	if got := call("Bearer "+key, "r1"); got != 401 {
		t.Errorf("a revoked key: %d, want 401 with no restart", got)
	}
	out.Reset()
	apikeyCmd([]string{"ls"}, &out)
	if !strings.Contains(out.String(), "alice") || !strings.Contains(out.String(), "revoked") {
		t.Errorf("apikey ls:\n%s", out.String())
	}

	// The routes that change the ring are not on the API listener.
	resp, err := http.Post(api.URL+"/add", "application/json", strings.NewReader(`{"id":"x","endpoint":"http://evil"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound || len(ring.Members()) != 1 {
		t.Errorf("/add on the API listener: %d, ring %+v", resp.StatusCode, ring.Members())
	}
}

func TestWithoutAuthNothingChanges(t *testing.T) {
	var seenAuth string
	memdoorllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenAuth = r.Header.Get("Authorization")
	}))
	defer memdoorllm.Close()
	ring := pool.New(0, 0)
	ring.Add(pool.Member{ID: "b", Endpoint: memdoorllm.URL})
	h := httptest.NewServer(pool.NewServer(ring).Handler())
	defer h.Close()
	req, _ := http.NewRequest(http.MethodPost, h.URL+"/v1/chat/completions", strings.NewReader("{}"))
	req.Header.Set("Authorization", "Bearer unused")
	req.Header.Set(pool.HeaderRun, "r1")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 || seenAuth != "Bearer unused" || ring.Runs()[0].Run != "r1" {
		t.Fatalf("status %d, the box saw %q, runs %+v", resp.StatusCode, seenAuth, ring.Runs())
	}
}
