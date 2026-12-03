package pool

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httputil"
	"net/url"
)

// The header memdoor sends with each model call: the run.
const HeaderRun = "X-Memdoor-Run"

// maxRedirectBody is the most of a chat request the pool reads before it
// redirects: a long conversation with images fits.
const maxRedirectBody = 64 << 20

// Chat forwards an OpenAI-style chat request to the box the ring gives its
// run, and streams the reply back. Memdoor talks only to hyperscalr: it names
// its run, and hyperscalr chooses the box.
func (s *Server) Chat(w http.ResponseWriter, r *http.Request) {
	run := r.Header.Get(HeaderRun)
	if run == "" {
		fail(w, http.StatusBadRequest, errors.New(HeaderRun+" is needed"))
		return
	}
	m, err := s.ring.Place(runKey(r, run))
	if err != nil {
		s.placeFailed(w, err)
		return
	}
	s.mu.Lock()
	delete(s.idle, m.ID)
	s.mu.Unlock()
	s.keep() // a new run is on disk before its first token, not after its last
	s.mu.Lock()
	redirect := s.redirect
	s.mu.Unlock()
	if redirect != nil && m.Public != "" {
		// The body is read for its model only; the client sends it again
		// to the box. 307 keeps the method and the body.
		var body struct {
			Model string `json:"model"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxRedirectBody)).Decode(&body); err != nil || body.Model == "" {
			fail(w, http.StatusBadRequest, errors.New("the request body needs a JSON object with a model"))
			return
		}
		to, err := redirect(Call{Box: m, Key: KeyID(r), Run: run, Model: body.Model})
		if err != nil {
			fail(w, http.StatusInternalServerError, err)
			return
		}
		w.Header().Set("Location", to)
		w.Header().Set("Cache-Control", "no-store")
		w.WriteHeader(http.StatusTemporaryRedirect)
		return
	}
	if s.pack {
		// A call past the box's slots waits here, not in memdoorllm: memdoorllm
		// queued a third run on a 2-slot box behind keep-alives for 5 min
		// (2026-11-28).
		slot := s.slots(m)
		select {
		case slot <- struct{}{}:
			defer func() { <-slot }()
		case <-r.Context().Done():
			return
		}
	}
	target, err := url.Parse(m.Endpoint)
	if err != nil {
		fail(w, http.StatusBadGateway, err)
		return
	}
	proxy := &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.URL.Path = "/v1/chat/completions"
			pr.Out.Host = target.Host
			// The client's key is the endpoint's business: a box never sees it.
			if KeyID(pr.In) != "" {
				pr.Out.Header.Del("Authorization")
			}
		},
		FlushInterval: -1, // a streamed reply goes out as it comes
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			// The box did not answer: the run stays placed, and memdoor may
			// ask again; the reply says which box and why.
			fail(w, http.StatusBadGateway, errors.New("box "+m.ID+": "+err.Error()))
		},
	}
	proxy.ServeHTTP(w, r)
}

// RunDone ends a run: its box is free for another, and the next call for
// that run is placed again.
func (s *Server) RunDone(w http.ResponseWriter, r *http.Request) {
	s.release(w, r)
}
