package pool

import (
	"context"
	"errors"
	"time"
)

// Renter rents and destroys boxes. The hyperscalr command implements it on
// vast.ai; a dry run logs the decisions and calls nothing.
type Renter interface {
	Rent(ctx context.Context) (Member, error)
	Destroy(ctx context.Context, id string) error
}

// Biller says what the pool's boxes have cost so far, in dollars: the
// boxes in the ring now and the ones destroyed before.
type Biller interface {
	Spent(ctx context.Context, ids []string) (float64, error)
}

// Loop applies the policy every interval: rent when the pool is full, drain
// and destroy the boxes that sat idle. With act false it only logs.
//
// With p.MaxSpend above 0 and a Renter that is a Biller, the pool closes
// once the boxes have cost that much: no new run is placed, and each box is
// destroyed when its runs have ended, with or without act.
func Loop(ctx context.Context, s *Server, p Policy, r Renter, interval time.Duration, act bool, logf func(string, ...any)) {
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		tick(ctx, s, p, r, act, logf)
	}
}

func tick(ctx context.Context, s *Server, p Policy, r Renter, act bool, logf func(string, ...any)) {
	defer s.keep()
	s.markIdle()
	members := s.ring.Members()
	if b, ok := r.(Biller); ok && p.MaxSpend > 0 && !s.Closed() {
		ids := make([]string, len(members))
		for i, m := range members {
			ids[i] = m.ID
		}
		if spent, err := b.Spent(ctx, ids); err != nil {
			logf("pool: spend not read: %v", err)
		} else if spent >= p.MaxSpend {
			logf("pool: $%.2f spent of $%.2f: closed, no new run; boxes are destroyed as their runs end", spent, p.MaxSpend)
			s.Close()
		}
	}
	if s.Closed() {
		for _, m := range members {
			if !m.Draining {
				s.ring.Drain(m.ID)
			}
			if m.Active == 0 {
				destroy(ctx, s, r, m.ID, logf)
			}
		}
		return
	}
	a := Decide(p, members, s.IdleFor())
	if a.Add {
		logf("pool: %d boxes, all busy: want one more", len(members))
		if act {
			if m, err := r.Rent(ctx); err != nil {
				if !errors.Is(err, ErrNoRent) {
					logf("pool: rent failed: %v", err)
				}
			} else if err := s.ring.Add(m); err != nil {
				logf("pool: add %s: %v", m.ID, err)
			} else {
				logf("pool: rented %s (%s) as %s", m.ID, m.Endpoint, m.ProviderID)
			}
		}
	}
	if a.Drain != "" {
		logf("pool: box %s idle past %s: drain", a.Drain, p.IdleFor)
		if act {
			if err := s.ring.Drain(a.Drain); err != nil {
				logf("pool: drain %s: %v", a.Drain, err)
			} else {
				destroy(ctx, s, r, a.Drain, logf)
			}
		}
	}
}

// ErrNoRent is a Renter that does not rent: the loop then only destroys.
var ErrNoRent = errors.New("pool: this pool does not rent")

// destroy forgets a drained box with no run and destroys it. A box that
// could not be destroyed goes back in the ring's record, drained, so the
// next tick tries again and it is not lost while it bills.
func destroy(ctx context.Context, s *Server, r Renter, id string, logf func(string, ...any)) {
	var was Member
	for _, m := range s.ring.Members() {
		if m.ID == id {
			was = m
		}
	}
	if err := s.ring.Remove(id); err != nil {
		logf("pool: %v: it is kept", err) // a run was placed meanwhile
		return
	}
	if err := r.Destroy(ctx, id); err != nil {
		logf("pool: destroy %s: %v; tried again next time", id, err)
		was.Draining = true
		s.ring.Add(was)
		return
	}
	s.forget(id)
	logf("pool: destroyed %s", id)
}
