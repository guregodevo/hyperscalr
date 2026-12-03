package pool

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func packedRing(t *testing.T, boxes, slots int) *Ring {
	t.Helper()
	r := New(0, 0)
	r.Pack()
	for i := 0; i < boxes; i++ {
		if err := r.Add(Member{ID: fmt.Sprintf("b%d", i), Endpoint: "http://x", Slots: slots}); err != nil {
			t.Fatal(err)
		}
	}
	return r
}

func holding(r *Ring) (boxes, most int) {
	for _, m := range r.Members() {
		if m.Active > 0 {
			boxes++
		}
		most = max(most, m.Active)
	}
	return
}

func TestAPackedRingFillsABoxBeforeTheNext(t *testing.T) {
	for _, c := range []struct{ boxes, slots, runs, want int }{
		{10, 2, 10, 5}, {10, 4, 10, 3}, {4, 1, 3, 3}, {3, 20, 21, 2}, {2, 2, 1, 1},
	} {
		r := packedRing(t, c.boxes, c.slots)
		for i := 0; i < c.runs; i++ {
			if _, err := r.Place(fmt.Sprintf("run-%d", i)); err != nil {
				t.Fatal(err)
			}
		}
		if boxes, most := holding(r); boxes != c.want || most > c.slots {
			t.Errorf("%d runs on %d boxes of %d slots: %d boxes hold runs (want %d), the fullest %d", c.runs, c.boxes, c.slots, boxes, c.want, most)
		}
	}
}

func TestAPackedRingKeepsARunOnItsBoxAndReusesAFreedSlot(t *testing.T) {
	r := packedRing(t, 3, 2)
	first, _ := r.Place("a")
	r.Place("b")
	third, _ := r.Place("c")
	if again, _ := r.Place("a"); again.ID != first.ID {
		t.Fatalf("run a moved from %s to %s", first.ID, again.ID)
	}
	if third.ID == first.ID {
		t.Fatalf("a third run went to the full box %s", first.ID)
	}
	// a ends: its box has a free slot again, and is as full as c's. The
	// next run fills one of the two, not the empty third box.
	r.Release("a")
	r.Place("d")
	if boxes, _ := holding(r); boxes != 2 {
		t.Fatalf("%d boxes hold runs, want 2", boxes)
	}
}

func TestAPackedRingPastEverySlotSpreadsTheExcess(t *testing.T) {
	r := packedRing(t, 2, 2)
	for i := 0; i < 6; i++ {
		r.Place(fmt.Sprintf("run-%d", i))
	}
	for _, m := range r.Members() {
		if m.Active != 3 {
			t.Fatalf("6 runs on 2 boxes of 2 slots: %s holds %d, want 3 each", m.ID, m.Active)
		}
	}
}

func TestAPackedRingSkipsADrainingBox(t *testing.T) {
	r := packedRing(t, 2, 4)
	a, _ := r.Place("a")
	r.Drain(a.ID)
	b, _ := r.Place("b")
	if b.ID == a.ID {
		t.Fatalf("a new run went to the draining box %s", a.ID)
	}
}

func TestWithoutPackSlotsChangeNothing(t *testing.T) {
	place := func(slots int) []string {
		r := New(0, 0)
		for i := 0; i < 5; i++ {
			r.Add(Member{ID: fmt.Sprintf("b%d", i), Endpoint: "http://x", Slots: slots})
		}
		var out []string
		for i := 0; i < 12; i++ {
			m, _ := r.Place(fmt.Sprintf("run-%d", i))
			out = append(out, m.ID)
		}
		return out
	}
	if a, b := place(0), place(8); strings.Join(a, ",") != strings.Join(b, ",") {
		t.Fatalf("slots changed the default placement:\n%v\n%v", a, b)
	}
}

// A packed pool sends a box as many calls at once as it has slots; the
// calls past them wait in the pool and are answered.
func TestAPackedPoolHoldsTheCallsPastABoxSlots(t *testing.T) {
	var now, peak atomic.Int32
	memdoorllm := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := now.Add(1)
		for {
			p := peak.Load()
			if n <= p || peak.CompareAndSwap(p, n) {
				break
			}
		}
		time.Sleep(30 * time.Millisecond)
		now.Add(-1)
		io.WriteString(w, "ok")
	}))
	defer memdoorllm.Close()
	for _, packed := range []bool{true, false} {
		now.Store(0)
		peak.Store(0)
		srv := NewServer(New(0, 0))
		if packed {
			srv.Pack()
		}
		srv.ring.Add(Member{ID: "b", Endpoint: memdoorllm.URL, Slots: 2})
		p := httptest.NewServer(srv.Handler())
		var wg sync.WaitGroup
		for i := 0; i < 6; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				req, _ := http.NewRequest(http.MethodPost, p.URL+"/v1/chat/completions", strings.NewReader("{}"))
				req.Header.Set(HeaderRun, fmt.Sprintf("run-%d", i))
				resp, err := http.DefaultClient.Do(req)
				if err != nil {
					t.Error(err)
					return
				}
				b, _ := io.ReadAll(resp.Body)
				resp.Body.Close()
				if resp.StatusCode != http.StatusOK || string(b) != "ok" {
					t.Errorf("call %d: %s %q", i, resp.Status, b)
				}
			}(i)
		}
		wg.Wait()
		p.Close()
		if got := peak.Load(); packed && got != 2 {
			t.Errorf("packed: the box had %d calls at once, want 2", got)
		} else if !packed && got < 3 {
			t.Errorf("not packed: the box had %d calls at once; the default must not hold calls", got)
		}
	}
}
