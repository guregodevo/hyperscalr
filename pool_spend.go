package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"

	"github.com/guregodevo/hyperscalr/pool"
	"github.com/guregodevo/hyperscalr/vast"
)

// vastRenter is the pool loop's hands on vast.ai: it destroys boxes and
// says what they cost. It does not rent: pool up does.
type vastRenter struct {
	instances func(context.Context) ([]vast.Instance, error)
	destroy   func(context.Context, int64) error
	now       func() time.Time
	mu        sync.Mutex
	// cost is what each box had cost when it was last seen: a destroyed
	// box keeps its last figure. Kept in spend.json beside the state, so a
	// restarted pool does not start from $0.
	cost map[string]float64
}

func newVastRenter(c *vast.Client) *vastRenter {
	r := &vastRenter{instances: c.Instances, destroy: c.Destroy, now: time.Now, cost: map[string]float64{}}
	if p, err := spendPath(); err == nil {
		if b, err := os.ReadFile(p); err == nil {
			json.Unmarshal(b, &r.cost)
		}
	}
	return r
}

func spendPath() (string, error) {
	dir, err := poolDir()
	return filepath.Join(dir, "spend.json"), err
}

func (r *vastRenter) Rent(context.Context) (pool.Member, error) { return pool.Member{}, pool.ErrNoRent }

func (r *vastRenter) Destroy(ctx context.Context, id string) error {
	n, err := strconv.ParseInt(id, 10, 64)
	if err != nil {
		return fmt.Errorf("box %s is not a vast.ai instance", id)
	}
	return r.destroy(ctx, n)
}

// Spent is the dollars the pool's boxes have cost: for each of ids and of
// the boxes pool up rented, vast.ai's $/h times the hours since it
// started, plus the last figure of every box seen before and gone since.
func (r *vastRenter) Spent(ctx context.Context, ids []string) (float64, error) {
	is, err := r.instances(ctx)
	if err != nil {
		return 0, err
	}
	mine := map[string]bool{}
	for _, id := range ids {
		mine[id] = true
	}
	if st, err := loadPoolState(); err == nil {
		for _, id := range st.Boxes {
			mine[fmt.Sprint(id)] = true
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, in := range is {
		id := fmt.Sprint(in.ID)
		if !mine[id] || in.StartDate <= 0 {
			continue
		}
		hours := r.now().Sub(time.Unix(int64(in.StartDate), 0)).Hours()
		if c := in.DPHTotal * hours; c > r.cost[id] {
			r.cost[id] = c
		}
	}
	total := 0.0
	for _, c := range r.cost {
		total += c
	}
	if p, err := spendPath(); err == nil {
		if b, err := json.Marshal(r.cost); err == nil && os.MkdirAll(filepath.Dir(p), 0o700) == nil {
			os.WriteFile(p, b, 0o600)
		}
	}
	return total, nil
}
