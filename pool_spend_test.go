package main

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/guregodevo/hyperscalr/vast"
)

func TestSpentIsVastPriceTimesHoursAndKeepsADestroyedBoxCost(t *testing.T) {
	dir := t.TempDir()
	old := poolDir
	poolDir = func() (string, error) { return dir, nil }
	t.Cleanup(func() { poolDir = old })
	if err := (poolState{Addr: "a", Model: "M", Slots: 1, Boxes: []int64{3}}).save(); err != nil {
		t.Fatal(err)
	}
	now := time.Unix(1_800_000_000, 0)
	start := float64(now.Add(-90 * time.Minute).Unix())
	boxes := []vast.Instance{
		{ID: 1, DPHTotal: 0.40, StartDate: start}, // in the ring
		{ID: 2, DPHTotal: 9.00, StartDate: start}, // other work: not counted
		{ID: 3, DPHTotal: 0.60, StartDate: start}, // rented by pool up, still installing
	}
	r := &vastRenter{now: func() time.Time { return now }, cost: map[string]float64{},
		instances: func(context.Context) ([]vast.Instance, error) { return boxes, nil }}
	got, err := r.Spent(context.Background(), []string{"1"})
	if err != nil || math.Abs(got-1.50) > 1e-9 {
		t.Fatalf("spent %v %v, want $1.50 (1.5 h of $0.40 and $0.60)", got, err)
	}
	// Box 1 is destroyed; half an hour later box 3 has cost more and box 1 the same.
	boxes = boxes[1:]
	now = now.Add(30 * time.Minute)
	got, _ = r.Spent(context.Background(), nil)
	if math.Abs(got-(0.60+1.20)) > 1e-9 {
		t.Fatalf("spent %v, want $1.80", got)
	}
	// A restarted pool reads what was spent.
	again := newVastRenter(vast.New())
	if math.Abs(again.cost["1"]-0.60) > 1e-9 || math.Abs(again.cost["3"]-1.20) > 1e-9 {
		t.Fatalf("after a restart: %v", again.cost)
	}
}
