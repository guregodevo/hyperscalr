package main

import (
	"crypto/ed25519"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/guregodevo/hyperscalr/grant"
	"github.com/guregodevo/hyperscalr/pool"
)

// THE REPLY DOES NOT PASS THROUGH THE POOL: a client that follows the 307
// sends the same body to the box, with the grant and without its API key.
func TestAChatCallIsRedirectedToTheBoxWithAGrant(t *testing.T) {
	pub, priv, _ := ed25519.GenerateKey(nil)
	type seen struct {
		auth, body string
		g          grant.Grant
		err        error
	}
	var got []seen
	box := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		g, err := grant.Verify(pub, r.URL.Query().Get("grant"), time.Now(), "63000001", "M")
		got = append(got, seen{r.Header.Get("Authorization"), string(b), g, err})
		if err != nil {
			http.Error(w, err.Error(), http.StatusUnauthorized)
			return
		}
		io.WriteString(w, "from the box")
	}))
	defer box.Close()
	tunnel := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "through the pool") }))
	defer tunnel.Close()

	ring := pool.New(0, 0)
	srv := pool.NewServer(ring)
	srv.RequireKey(func(k string) (string, bool) { return "key_1", k == "secret" })
	srv.Redirect(func(c pool.Call) (string, error) { return grantURL(priv, c, time.Now().Add(time.Minute), 4096) })
	api := httptest.NewServer(srv.API())
	defer api.Close()

	chat := func(client *http.Client, body string) (*http.Response, string) {
		req, _ := http.NewRequest(http.MethodPost, api.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer secret")
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(pool.HeaderRun, "r1")
		resp, err := client.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		return resp, string(b)
	}
	const body = `{"model":"M","messages":[{"role":"user","content":"hi"}]}`

	// A box with no public address: forwarded, as without --redirect.
	ring.Add(pool.Member{ID: "63000001", Endpoint: tunnel.URL})
	if resp, b := chat(http.DefaultClient, body); resp.StatusCode != 200 || b != "through the pool" {
		t.Fatalf("no public address: %d %q", resp.StatusCode, b)
	}

	// The box is on another host name than the pool, as a GPU host is: Go,
	// curl and memdoor drop Authorization when a redirect leaves the host.
	// (Go keeps it for the same host on another port, and for a subdomain
	// of the first host: a GPU host must not be named under the endpoint's
	// own name.)
	boxURL := strings.Replace(box.URL, "127.0.0.1", "localhost", 1)
	ring.Add(pool.Member{ID: "63000001", Endpoint: tunnel.URL, Public: boxURL})
	noFollow := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, _ := chat(noFollow, body)
	loc := resp.Header.Get("Location")
	if resp.StatusCode != http.StatusTemporaryRedirect || !strings.HasPrefix(loc, boxURL+"/v1/chat/completions?grant=") {
		t.Fatalf("the pool answered %d, Location %q", resp.StatusCode, loc)
	}
	if strings.Contains(loc, "secret") {
		t.Fatal("the API key is in the redirect")
	}

	resp, b := chat(http.DefaultClient, body)
	if resp.StatusCode != 200 || b != "from the box" || len(got) != 1 {
		t.Fatalf("following the redirect: %d %q, the box saw %d calls", resp.StatusCode, b, len(got))
	}
	s := got[0]
	if s.err != nil || s.body != body || s.auth != "" {
		t.Fatalf("the box saw: err %v, body %q, Authorization %q", s.err, s.body, s.auth)
	}
	if s.g.Key != "key_1" || s.g.Run != "r1" || s.g.Model != "M" || s.g.Host != "63000001" || s.g.MaxTokens != 4096 {
		t.Fatalf("the grant: %+v", s.g)
	}

	// The grant is for model M: the same redirect with another model in the body is the box's to refuse.
	if resp, _ := chat(http.DefaultClient, `{"model":"N"}`); resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("a grant for N on a box that serves M: %d, want 401", resp.StatusCode)
	}
	if resp, b := chat(noFollow, `not json`); resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("a body with no model: %d %s", resp.StatusCode, b)
	}
	if runs := ring.Runs(); len(runs) != 1 || runs[0].Run != "key_1/r1" {
		t.Fatalf("runs %+v: the redirected run is placed like any other", runs)
	}
}

func TestTheGrantKeyIsMadeOnceAndKept(t *testing.T) {
	dir := t.TempDir()
	old := poolDir
	poolDir = func() (string, error) { return dir, nil }
	t.Cleanup(func() { poolDir = old })
	a, err := grantKey()
	if err != nil {
		t.Fatal(err)
	}
	b, _ := grantKey()
	if !a.Equal(b) {
		t.Fatal("a second call made another key")
	}
	var out strings.Builder
	g, _ := grant.Sign(a, grant.Grant{Key: "k", Model: "M", Run: "r", Host: "h", Expires: time.Now().Add(time.Minute).Unix()})
	if err := grantCmd([]string{"verify", g, "h", "M"}, &out); err != nil || !strings.Contains(out.String(), "valid: key k, run r") {
		t.Fatalf("grant verify: %v %q", err, out.String())
	}
	if err := grantCmd([]string{"verify", g, "other", "M"}, &out); err == nil {
		t.Fatal("grant verify accepted a grant for another host")
	}
}
