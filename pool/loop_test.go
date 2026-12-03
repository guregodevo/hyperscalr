package pool

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

type fakeRenter struct {
	spent     float64
	destroyed []string
	failing   bool
}

func (f *fakeRenter) Rent(context.Context) (Member, error) { return Member{}, ErrNoRent }
func (f *fakeRenter) Destroy(_ context.Context, id string) error {
	if f.failing {
		return errors.New("vast.ai said no")
	}
	f.destroyed = append(f.destroyed, id)
	return nil
}
func (f *fakeRenter) Spent(context.Context, []string) (float64, error) { return f.spent, nil }

func loopServer(t *testing.T, boxes int) (*Server, *time.Time) {
	t.Helper()
	s := NewServer(New(0, 0))
	now := time.Unix(1_800_000_000, 0)
	s.now = func() time.Time { return now }
	for i := 0; i < boxes; i++ {
		s.ring.Add(Member{ID: fmt.Sprintf("b%d", i), Endpoint: "http://x"})
	}
	return s, &now
}

func ids(s *Server) []string {
	var out []string
	for _, m := range s.ring.Members() {
		out = append(out, m.ID)
	}
	return out
}

var quiet = func(string, ...any) {}

func TestTheLoopDestroysABoxIdlePastTheLimitOnlyWithAct(t *testing.T) {
	for _, act := range []bool{false, true} {
		s, now := loopServer(t, 2)
		r := &fakeRenter{}
		p := Policy{Min: 0, Max: 4, IdleFor: 5 * time.Minute}
		s.ring.Place("run") // one box is busy
		busy := s.ring.Runs()[0].Member
		tick(context.Background(), s, p, r, act, quiet) // the idle clock starts
		*now = now.Add(4 * time.Minute)
		tick(context.Background(), s, p, r, act, quiet)
		if len(r.destroyed) != 0 {
			t.Fatalf("act %v: destroyed %v after 4 of 5 minutes", act, r.destroyed)
		}
		*now = now.Add(2 * time.Minute)
		tick(context.Background(), s, p, r, act, quiet)
		if !act {
			if len(r.destroyed) != 0 || len(ids(s)) != 2 {
				t.Fatalf("without act: destroyed %v, ring %v", r.destroyed, ids(s))
			}
			continue
		}
		if len(r.destroyed) != 1 || r.destroyed[0] == busy || !slices.Equal(ids(s), []string{busy}) {
			t.Fatalf("destroyed %v, ring %v; want the idle box gone and %s kept", r.destroyed, ids(s), busy)
		}
		// The run ends: its box is destroyed 5 minutes later, not before.
		s.ring.Release("run")
		tick(context.Background(), s, p, r, act, quiet)
		*now = now.Add(6 * time.Minute)
		tick(context.Background(), s, p, r, act, quiet)
		if len(r.destroyed) != 2 || len(ids(s)) != 0 {
			t.Fatalf("after the run: destroyed %v, ring %v", r.destroyed, ids(s))
		}
	}
}

func TestMinBoxesAreKept(t *testing.T) {
	s, now := loopServer(t, 2)
	r := &fakeRenter{}
	p := Policy{Min: 1, Max: 4, IdleFor: time.Minute}
	for i := 0; i < 4; i++ {
		tick(context.Background(), s, p, r, true, quiet)
		*now = now.Add(2 * time.Minute)
	}
	if len(r.destroyed) != 1 || len(ids(s)) != 1 {
		t.Fatalf("destroyed %v, ring %v; want one box kept", r.destroyed, ids(s))
	}
}

func TestABoxThatCouldNotBeDestroyedIsTriedAgain(t *testing.T) {
	s, now := loopServer(t, 1)
	r := &fakeRenter{failing: true}
	p := Policy{Min: 0, Max: 4, IdleFor: time.Minute}
	tick(context.Background(), s, p, r, true, quiet)
	*now = now.Add(2 * time.Minute)
	tick(context.Background(), s, p, r, true, quiet)
	if ms := s.ring.Members(); len(ms) != 1 || !ms[0].Draining {
		t.Fatalf("ring %+v: the box must stay known, drained", ms)
	}
	if _, err := s.ring.Place("new"); err == nil {
		t.Fatal("a run was placed on a box being destroyed")
	}
	r.failing = false
	s.Close() // the closed pool destroys every box with no run
	tick(context.Background(), s, p, r, true, quiet)
	if len(r.destroyed) != 1 || len(ids(s)) != 0 {
		t.Fatalf("destroyed %v, ring %v", r.destroyed, ids(s))
	}
}

func TestAtTheDollarCeilingNoNewRunIsPlacedAndBoxesGoAsTheirRunsEnd(t *testing.T) {
	s, _ := loopServer(t, 2)
	memdoorllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("ok")) }))
	defer memdoorllm.Close()
	for _, id := range ids(s) {
		s.ring.Add(Member{ID: id, Endpoint: memdoorllm.URL})
	}
	h := httptest.NewServer(s.Handler())
	defer h.Close()
	call := func(run string) int {
		req, _ := http.NewRequest(http.MethodPost, h.URL+"/v1/chat/completions", strings.NewReader("{}"))
		req.Header.Set(HeaderRun, run)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	r := &fakeRenter{spent: 1.99}
	p := Policy{Min: 1, Max: 4, MaxSpend: 2}
	if got := call("old"); got != http.StatusOK {
		t.Fatalf("under the ceiling: %d", got)
	}
	holder := s.ring.Runs()[0].Member
	tick(context.Background(), s, p, r, false, quiet)
	if s.Closed() || len(r.destroyed) != 0 {
		t.Fatalf("$1.99 of $2: closed %v, destroyed %v", s.Closed(), r.destroyed)
	}
	r.spent = 2.01
	tick(context.Background(), s, p, r, false, quiet) // act is off: the ceiling destroys anyway
	if !s.Closed() || len(r.destroyed) != 1 || r.destroyed[0] == holder {
		t.Fatalf("at the ceiling: closed %v, destroyed %v (the run is on %s)", s.Closed(), r.destroyed, holder)
	}
	if got := call("new"); got != http.StatusTooManyRequests {
		t.Fatalf("a new run at the ceiling: %d, want 429", got)
	}
	if got := call("old"); got != http.StatusOK {
		t.Fatalf("the run placed before the ceiling: %d, want 200", got)
	}
	s.ring.Release("old")
	tick(context.Background(), s, p, r, false, quiet)
	if len(r.destroyed) != 2 || len(ids(s)) != 0 {
		t.Fatalf("after the last run: destroyed %v, ring %v", r.destroyed, ids(s))
	}
}
