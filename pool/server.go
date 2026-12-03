package pool

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strconv"
	"strings"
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
	ring     *Ring
	mu       sync.Mutex
	idle     map[string]time.Time // when each box last had no steps
	now      func() time.Time
	check    func(string) (string, bool) // the API key check, nil for none
	usage    http.Handler                // the boxes' usage reports, nil for none
	redirect func(Call) (string, error)  // the address a call is sent on to, nil to forward
	limits   Limits                      // per key, zero for none
	keys     map[string]*keyUse          // a key's calls in flight and its rate
	save     func(Snapshot)              // keeps the ring across a restart, nil for none
	saved    uint64                      // the ring's version at the last save
	closed   bool                        // the dollar ceiling is reached: no new run
	pack     bool                        // calls past a box's slots wait here
	sem      map[string]chan struct{}    // a packed box's calls in flight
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

// Handler is the server's routes on one listener: the API and the
// management routes together, for a pool on localhost.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	s.apiRoutes(mux)
	s.adminRoutes(mux)
	return mux
}

// API is the routes a client calls: /v1/chat/completions and /v1/run/done.
// With RequireKey set, each needs a valid key.
func (s *Server) API() http.Handler {
	mux := http.NewServeMux()
	s.apiRoutes(mux)
	return mux
}

// Admin is the routes that change the ring. On a public host they are
// served on another listener, bound to localhost.
func (s *Server) Admin() http.Handler {
	mux := http.NewServeMux()
	s.adminRoutes(mux)
	return mux
}

func (s *Server) apiRoutes(mux *http.ServeMux) {
	mux.HandleFunc("POST /v1/chat/completions", s.keyed(s.limited(s.Chat)))
	mux.HandleFunc("POST /v1/run/done", s.keyed(s.kept(s.RunDone)))
	if s.usage != nil {
		// A box posts here, not a client: no API key, the handler checks
		// the box's signature.
		mux.Handle("POST /v1/usage", s.usage)
	}
}

func (s *Server) adminRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /box", s.kept(s.box))
	mux.HandleFunc("POST /release", s.kept(s.release))
	mux.HandleFunc("GET /ring", s.ringState)
	mux.HandleFunc("POST /add", s.kept(s.add))
	mux.HandleFunc("POST /drain", s.kept(s.drain))
	mux.HandleFunc("POST /remove", s.kept(s.remove))
}

// Keep calls save with the ring's boxes and runs after a request or a tick
// of the loop changed them, so a restarted pool can Restore them.
func (s *Server) Keep(save func(Snapshot)) {
	s.mu.Lock()
	s.save, s.saved = save, s.ring.Version()
	s.mu.Unlock()
}

// Restore puts a kept snapshot back: the boxes, the runs and their boxes,
// and whether the pool was closed at its ceiling.
func (s *Server) Restore(snap Snapshot) error {
	if snap.Closed {
		s.Close()
	}
	return s.ring.Restore(snap)
}

// keep saves the ring when it changed since the last save.
func (s *Server) keep() {
	s.mu.Lock()
	save, v := s.save, s.ring.Version()
	changed := save != nil && v != s.saved
	closed := s.closed
	if changed {
		s.saved = v
	}
	s.mu.Unlock()
	if changed {
		save(Snapshot{Members: s.ring.Members(), Runs: s.ring.Runs(), Closed: closed})
	}
}

// kept wraps a handler: what it changed in the ring is saved before the
// next request is read.
func (s *Server) kept(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer s.keep()
		next(w, r)
	}
}

// RequireKey makes the API routes answer 401 to a request whose
// `Authorization: Bearer <key>` check does not accept, before a box is
// chosen. check returns the key's id, which is not the key.
func (s *Server) RequireKey(check func(key string) (id string, ok bool)) {
	s.mu.Lock()
	s.check = check
	s.mu.Unlock()
}

// Call is one chat call the pool has placed, for a redirect.
type Call struct {
	Box   Member
	Key   string // the API key's id, "" on a pool with no keys
	Run   string // as the client named it
	Model string // the request body's "model"
}

// Redirect makes the pool answer a chat call for a box that has a Public
// address with 307 to the address to returns, in place of forwarding it:
// the client sends the same request there and the reply does not pass
// through the pool. A box with no Public address is forwarded to as before.
func (s *Server) Redirect(to func(Call) (string, error)) {
	s.mu.Lock()
	s.redirect = to
	s.mu.Unlock()
}

// TakeUsage serves POST /v1/usage on the API routes with h: where a box's
// memdoorllm says what each redirected call cost. Set before Handler or API.
func (s *Server) TakeUsage(h http.Handler) {
	s.mu.Lock()
	s.usage = h
	s.mu.Unlock()
}

// Limits bound what one key may ask of a keyed pool. Zero is no limit.
type Limits struct {
	PerMinute  int // chat calls a minute; a key may burst to this many at once
	Concurrent int // chat calls in flight
}

// Limit sets the limits of every key. A call past one gets 429 with
// Retry-After before a box is chosen. /v1/run/done is never limited: a
// client must always be able to end its run.
func (s *Server) Limit(l Limits) {
	s.mu.Lock()
	s.limits, s.keys = l, map[string]*keyUse{}
	s.mu.Unlock()
}

// keyUse is one key's calls in flight and its token bucket.
type keyUse struct {
	inFlight int
	tokens   float64
	at       time.Time
}

// admit counts a call of key id in, or says how long to wait. done must be
// called when an admitted call ends.
func (s *Server) admit(id string) (done func(), retry time.Duration, ok bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	l := s.limits
	if id == "" || (l.PerMinute <= 0 && l.Concurrent <= 0) {
		return func() {}, 0, true
	}
	now := s.now()
	u := s.keys[id]
	if u == nil {
		u = &keyUse{tokens: float64(l.PerMinute), at: now}
		s.keys[id] = u
	}
	if l.Concurrent > 0 && u.inFlight >= l.Concurrent {
		return nil, time.Second, false
	}
	if l.PerMinute > 0 {
		per := float64(l.PerMinute) / 60 // tokens a second
		u.tokens = min(float64(l.PerMinute), u.tokens+now.Sub(u.at).Seconds()*per)
		u.at = now
		if u.tokens < 1 {
			return nil, time.Duration((1-u.tokens)/per*float64(time.Second)) + time.Second, false
		}
		u.tokens--
	}
	u.inFlight++
	return func() {
		s.mu.Lock()
		u.inFlight--
		s.mu.Unlock()
	}, 0, true
}

// limited holds a key to the pool's limits.
func (s *Server) limited(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		done, retry, ok := s.admit(KeyID(r))
		if !ok {
			w.Header().Set("Retry-After", strconv.Itoa(int(retry.Seconds())))
			fail(w, http.StatusTooManyRequests, errors.New("this key is at its limit of calls; try again after Retry-After seconds"))
			return
		}
		defer done()
		next(w, r)
	}
}

type keyIDCtx struct{}

// KeyID is the id of the key a request came with, "" on a pool with no keys.
func KeyID(r *http.Request) string {
	id, _ := r.Context().Value(keyIDCtx{}).(string)
	return id
}

// keyed lets a request through when no key is required or its key is
// valid. A run is then the key's own: two keys that name the same run do
// not share a box's placement or end each other's run.
func (s *Server) keyed(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		s.mu.Lock()
		check := s.check
		s.mu.Unlock()
		if check == nil {
			next(w, r)
			return
		}
		key, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
		id, valid := "", false
		if ok && key != "" {
			id, valid = check(key)
		}
		if !valid {
			w.Header().Set("WWW-Authenticate", "Bearer")
			fail(w, http.StatusUnauthorized, errors.New("a valid API key is needed: Authorization: Bearer KEY"))
			return
		}
		next(w, r.WithContext(context.WithValue(r.Context(), keyIDCtx{}, id)))
	}
}

// runKey is the ring's name for a request's run: the run alone on a pool
// with no keys, as before; the key's id and the run on a keyed pool.
func runKey(r *http.Request, run string) string {
	if id := KeyID(r); id != "" && run != "" {
		return id + "/" + run
	}
	return run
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
	if err := s.ring.Release(runKey(r, run)); err != nil {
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
