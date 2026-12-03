// Package pool places runs on rented boxes: a consistent-hash ring over the
// boxes, with bounded load, sticky until the run is released. A run is a
// workflow run, or one TUI turn with no workflow. Boxes
// may be added or drained at any moment; a step on a drained box stays there
// until it finishes.
package pool

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"
)

// Member is one box in the pool.
type Member struct {
	ID         string `json:"id"`          // the rented instance's id
	Endpoint   string `json:"endpoint"`    // memdoorllm's base address, http://host:port
	ProviderID string `json:"provider_id"` // the memdoor provider id that names this box, e.g. gpu2
	Draining   bool   `json:"draining"`    // no new runs; the runs it has keep it
	Active     int    `json:"active"`      // runs on it now
	// Slots is how many requests its memdoorllm decodes together
	// (MEMDOORLLM_PARALLEL). 0 counts as 1. Only a packed ring reads it.
	Slots int `json:"slots,omitempty"`
	// Public is the address a client reaches the box's memdoorllm at
	// (https://host:port), for a pool that redirects. "" on a box reached
	// only through the pool.
	Public string `json:"public,omitempty"`
	// Host is the box's name in its grants and its usage reports: what its
	// memdoorllm was started with (the instance's label). "": the ID.
	Host string `json:"host,omitempty"`
}

// GrantHost is the name a grant for this box carries.
func (m Member) GrantHost() string {
	if m.Host != "" {
		return m.Host
	}
	return m.ID
}

// slots is the runs a box holds before a packed ring uses the next.
func (m Member) slots() int {
	if m.Slots < 1 {
		return 1
	}
	return m.Slots
}

// Assignment is where one run is.
type Assignment struct {
	Run    string `json:"run"`
	Member string `json:"member"`
}

// ErrEmpty is returned when no box is live.
var ErrEmpty = errors.New("pool: no box is live")

// Ring places steps on boxes.
type Ring struct {
	mu      sync.Mutex
	vnodes  int
	load    float64 // bounded-load factor c: a box takes at most c times the average
	pack    bool    // fill a box to its slots before using the next
	members map[string]*Member
	points  []point           // the live boxes' virtual nodes, sorted by hash
	sticky  map[string]string // run -> member id
	version uint64            // counts the changes, for a server that saves them
}

// Snapshot is a ring's boxes and runs, to keep across a restart.
type Snapshot struct {
	Members []Member     `json:"members"`
	Runs    []Assignment `json:"runs"`
	Closed  bool         `json:"closed,omitempty"`
}

// Version changes whenever a box or a run does.
func (r *Ring) Version() uint64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.version
}

// Restore puts a snapshot's boxes and runs in an empty ring. A run whose
// box is not among them is dropped: its next call is placed again.
func (r *Ring) Restore(s Snapshot) error {
	for _, m := range s.Members {
		m.Active = 0
		if err := r.Add(m); err != nil {
			return err
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, a := range s.Runs {
		if m, ok := r.members[a.Member]; ok {
			r.sticky[a.Run] = a.Member
			m.Active++
		}
	}
	return nil
}

type point struct {
	h  uint64
	id string
}

// New returns an empty ring. vnodes is the virtual nodes per box (150 is
// plenty for a handful of boxes); load is the bounded-load factor (1.25).
func New(vnodes int, load float64) *Ring {
	if vnodes <= 0 {
		vnodes = 150
	}
	if load < 1 {
		load = 1.25
	}
	return &Ring{vnodes: vnodes, load: load, members: map[string]*Member{}, sticky: map[string]string{}}
}

// Pack makes the ring fill a box to its slots before it uses the next: a
// new run goes to the live box with a free slot that holds the most runs,
// so ten runs on boxes of four slots sit on three boxes and the others
// drain by the idle policy. With every live box full, the box with the
// fewest runs past its slots takes it, and its calls wait in the pool.
func (r *Ring) Pack() {
	r.mu.Lock()
	r.pack = true
	r.mu.Unlock()
}

// packed is the box a packed ring gives a new run. Called with mu held and
// at least one live box.
func (r *Ring) packed() *Member {
	var pick *Member
	free := func(m *Member) int { return m.slots() - m.Active }
	for _, m := range r.members {
		if m.Draining {
			continue
		}
		switch {
		case pick == nil:
			pick = m
		case (free(m) > 0) != (free(pick) > 0): // a free slot before a full box
			if free(m) > 0 {
				pick = m
			}
		case free(m) > 0: // both have room: the fullest
			if m.Active > pick.Active || (m.Active == pick.Active && m.ID < pick.ID) {
				pick = m
			}
		default: // both full: the least past its slots
			if free(m) > free(pick) || (free(m) == free(pick) && m.ID < pick.ID) {
				pick = m
			}
		}
	}
	return pick
}

// hash places a key or a virtual node on the ring: SHA-256, whose output is
// uniform even for near-identical strings such as "a#0" and "a#1" (FNV's was
// not, and one box took 3x another's share).
func hash(s string) uint64 {
	sum := sha256.Sum256([]byte(s))
	return binary.BigEndian.Uint64(sum[:8])
}

// Add puts a box on the ring. A box with the same id replaces the old one.
func (r *Ring) Add(m Member) error {
	if m.ID == "" || m.Endpoint == "" {
		return fmt.Errorf("pool: a box needs an id and an endpoint")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if old, ok := r.members[m.ID]; ok {
		m.Active = old.Active
	}
	mc := m
	r.members[m.ID] = &mc
	r.version++
	r.rebuild()
	return nil
}

// Drain takes a box out of the ring for new steps. Its steps keep it until
// they are released; Remove destroys its record once it is empty.
func (r *Ring) Drain(id string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	m, ok := r.members[id]
	if !ok {
		return fmt.Errorf("pool: no box %s", id)
	}
	m.Draining = true
	r.version++
	r.rebuild()
	return nil
}

// Remove forgets a box that has no steps on it.
func (r *Ring) Remove(id string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	m, ok := r.members[id]
	if !ok {
		return fmt.Errorf("pool: no box %s", id)
	}
	if m.Active > 0 {
		return fmt.Errorf("pool: box %s has %d runs", id, m.Active)
	}
	delete(r.members, id)
	r.version++
	r.rebuild()
	return nil
}

// rebuild recomputes the ring from the live boxes. Called with mu held.
func (r *Ring) rebuild() {
	r.points = r.points[:0]
	for _, m := range r.members {
		if m.Draining {
			continue
		}
		for i := 0; i < r.vnodes; i++ {
			r.points = append(r.points, point{h: hash(fmt.Sprintf("%s#%d", m.ID, i)), id: m.ID})
		}
	}
	sort.Slice(r.points, func(i, j int) bool { return r.points[i].h < r.points[j].h })
}

func (r *Ring) live() int {
	n := 0
	for _, m := range r.members {
		if !m.Draining {
			n++
		}
	}
	return n
}

// Place returns the box for a run. A run placed before keeps its box while
// that box exists, drained or not. A new run goes to the first live box
// clockwise from its key that is under the load bound; with every live box
// at its bound, the least loaded one.
func (r *Ring) Place(run string) (Member, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if id, ok := r.sticky[run]; ok {
		if m, ok := r.members[id]; ok {
			return *m, nil
		}
		delete(r.sticky, run) // its box was removed: place it again
		r.version++
	}
	n := r.live()
	if n == 0 {
		return Member{}, ErrEmpty
	}
	if r.pack {
		pick := r.packed()
		pick.Active++
		r.sticky[run] = pick.ID
		r.version++
		return *pick, nil
	}
	total := 0
	for _, m := range r.members {
		total += m.Active
	}
	bound := int(math.Ceil(r.load * float64(total+1) / float64(n)))
	if bound < 1 {
		bound = 1
	}
	h := hash(run)
	start := sort.Search(len(r.points), func(i int) bool { return r.points[i].h >= h })
	var pick *Member
	for i := 0; i < len(r.points); i++ {
		p := r.points[(start+i)%len(r.points)]
		m := r.members[p.id]
		if m.Active < bound {
			pick = m
			break
		}
	}
	if pick == nil { // every live box at the bound: the least loaded
		for _, m := range r.members {
			if !m.Draining && (pick == nil || m.Active < pick.Active || (m.Active == pick.Active && m.ID < pick.ID)) {
				pick = m
			}
		}
	}
	pick.Active++
	r.sticky[run] = pick.ID
	r.version++
	return *pick, nil
}

// Release ends a run: its box is free for another.
func (r *Ring) Release(run string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	id, ok := r.sticky[run]
	if !ok {
		return fmt.Errorf("pool: no run %s", run)
	}
	delete(r.sticky, run)
	r.version++
	if m, ok := r.members[id]; ok && m.Active > 0 {
		m.Active--
	}
	return nil
}

// Members returns the boxes, sorted by id.
func (r *Ring) Members() []Member {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]Member, 0, len(r.members))
	for _, m := range r.members {
		out = append(out, *m)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

// Runs returns the runs placed now, sorted by run.
func (r *Ring) Runs() []Assignment {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]Assignment, 0, len(r.sticky))
	for run, id := range r.sticky {
		out = append(out, Assignment{Run: run, Member: id})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Run < out[j].Run })
	return out
}
