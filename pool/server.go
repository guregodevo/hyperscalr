package pool

import (
	"encoding/json"
	"errors"
	"net/http"
	"sync"
	"time"
)

// Server is the HTTP face of a ring: memdoor talks to it, and it talks to the boxes.
//
//	POST /v1/chat/completions   a model call, with X-Memdoor-Run: forwarded to the run's box
//	POST /v1/run/done?run=R   the run ends: its box is free
//	GET  /box?run=R   the box for a run, for status (sticky)
//	POST /release?run=R   the same as /v1/run/done
//	GET  /ring               the boxes and the runs placed now
//	POST /add                a box (JSON Member); a known id is replaced
//	POST /drain?id=B         no new steps on B; its steps finish there
//	POST /remove?id=B        forget B once it has no steps
type Server struct {
	ring   *Ring
	mu     sync.Mutex
	idle   map[string]time.Time // when each box last had no steps
	now    func() time.Time
	closed bool                     // the dollar ceiling is reached: no new run
	pack   bool                     // calls past a box's slots wait here
	sem    map[string]chan struct{} // a packed box's calls in flight
}

// Pack fills each box to its slots before the next is used (Ring.Pack) and
// holds the calls past a box's slots until one of its calls ends.
func (s *Server) Pack() {
	s.ring.Pack()
	s.mu.Lock()
	s.pack, s.sem = true, map[string]chan struct{}{}
	s.mu.Unlock()
}

// slots is the semaphore of m's calls in flight. A box added again with
// another slot count gets a new one; the calls in flight end on the old.
func (s *Server) slots(m Member) chan struct{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	c, ok := s.sem[m.ID]
	if !ok || cap(c) != m.slots() {
		c = make(chan struct{}, m.slots())
		s.sem[m.ID] = c
	}
	return c
}

// NewServer serves ring.
func NewServer(ring *Ring) *Server {
	return &Server{ring: ring, idle: map[string]time.Time{}, now: time.Now}
}

// Handler is the server's routes.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.Chat)
	mux.HandleFunc("POST /v1/run/done", s.RunDone)
	mux.HandleFunc("GET /box", s.box)
	mux.HandleFunc("POST /release", s.release)
	mux.HandleFunc("GET /ring", s.ringState)
	mux.HandleFunc("POST /add", s.add)
	mux.HandleFunc("POST /drain", s.drain)
	mux.HandleFunc("POST /remove", s.remove)
	return mux
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

func fail(w http.ResponseWriter, code int, err error) {
	writeJSON(w, code, map[string]string{"error": err.Error()})
}

func (s *Server) box(w http.ResponseWriter, r *http.Request) {
	run := r.URL.Query().Get("run")
	if run == "" {
		fail(w, http.StatusBadRequest, errors.New("run is needed"))
		return
	}
	m, err := s.ring.Place(run)
	if err != nil {
		s.placeFailed(w, err)
		return
	}
	s.mu.Lock()
	delete(s.idle, m.ID)
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, m)
}

func (s *Server) release(w http.ResponseWriter, r *http.Request) {
	run := r.URL.Query().Get("run")
	if err := s.ring.Release(run); err != nil {
		fail(w, http.StatusNotFound, err)
		return
	}
	s.markIdle()
	writeJSON(w, http.StatusOK, map[string]string{"released": run})
}

func (s *Server) ringState(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"members": s.ring.Members(), "runs": s.ring.Runs(), "closed": s.Closed()})
}

func (s *Server) add(w http.ResponseWriter, r *http.Request) {
	var m Member
	if err := json.NewDecoder(r.Body).Decode(&m); err != nil {
		fail(w, http.StatusBadRequest, err)
		return
	}
	if err := s.ring.Add(m); err != nil {
		fail(w, http.StatusBadRequest, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"added": m.ID})
}

func (s *Server) drain(w http.ResponseWriter, r *http.Request) {
	id := r.URL.Query().Get("id")
	if err := s.ring.Drain(id); err != nil {
		fail(w, http.StatusNotFound, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"draining": id})
}

func (s *Server) remove(w http.ResponseWriter, r *http.Request) {
	id := r.URL.Query().Get("id")
	if err := s.ring.Remove(id); err != nil {
		fail(w, http.StatusConflict, err)
		return
	}
	s.mu.Lock()
	delete(s.idle, id)
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]string{"removed": id})
}

// Close ends the placing of new runs: the pool's dollar ceiling is reached.
// A run placed before keeps its box until it is done.
func (s *Server) Close() {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
}

// Closed is whether the pool takes no new run.
func (s *Server) Closed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

// ErrCeiling is the answer to a new run on a closed pool.
var ErrCeiling = errors.New("pool: the dollar ceiling is reached, no new run is placed")

// placeFailed answers a run that got no box: 429 when the pool is closed
// at its ceiling, 503 when it has no live box.
func (s *Server) placeFailed(w http.ResponseWriter, err error) {
	if s.Closed() {
		fail(w, http.StatusTooManyRequests, ErrCeiling)
		return
	}
	fail(w, http.StatusServiceUnavailable, err)
}

// forget drops what the server keeps about a box that is gone.
func (s *Server) forget(id string) {
	s.mu.Lock()
	delete(s.idle, id)
	delete(s.sem, id)
	s.mu.Unlock()
}

// markIdle records when each box last had no runs, for the scale policy.
func (s *Server) markIdle() {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	for _, m := range s.ring.Members() {
		if m.Active == 0 {
			if _, ok := s.idle[m.ID]; !ok {
				s.idle[m.ID] = now
			}
		} else {
			delete(s.idle, m.ID)
		}
	}
}

// IdleFor is how long each box has had no runs.
func (s *Server) IdleFor() map[string]time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := map[string]time.Duration{}
	now := s.now()
	for id, since := range s.idle {
		out[id] = now.Sub(since)
	}
	return out
}
