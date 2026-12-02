package main

import (
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"

	"github.com/guregodevo/hyperscalr/vast"
)

// fakeBoxes rents instance ids 100, 101, ... and says which never start.
type fakeBoxes struct {
	stuck     map[int64]bool // instance ids that never run
	rented    []int64        // offer ids, in order
	destroyed []int64
	next      int64
}

func (f *fakeBoxes) replacer(spares []vast.Offer, out io.Writer) *replacer {
	f.next = 100
	return &replacer{
		spares: spares, tries: replaceTries, out: out,
		rent: func(oid int64) (int64, error) {
			f.rented = append(f.rented, oid)
			f.next++
			return f.next, nil
		},
		destroy: func(id int64) error { f.destroyed = append(f.destroyed, id); return nil },
		wait: func(id int64) error {
			if f.stuck[id] {
				return fmt.Errorf("instance %d: %w after 15m0s (loading)", id, errNotStarted)
			}
			return nil
		},
	}
}

// AN INSTANCE THAT DOES NOT START IS DESTROYED AND THE NEXT HOST RENTED: the
// spare on the stuck instance's own host is passed over.
func TestAStuckInstanceIsReplacedOnAnotherHost(t *testing.T) {
	f := &fakeBoxes{stuck: map[int64]bool{100: true, 101: true}}
	var out strings.Builder
	r := f.replacer([]vast.Offer{{ID: 2, MachineID: 7}, {ID: 3, MachineID: 8}, {ID: 4, MachineID: 9}}, &out)
	r.bad(vast.Offer{ID: 1, MachineID: 7})
	id, err := r.run(100)
	if err != nil || id != 102 {
		t.Fatalf("id %d err %v", id, err)
	}
	if fmt.Sprint(f.rented) != "[3 4]" || fmt.Sprint(f.destroyed) != "[100 101]" {
		t.Fatalf("rented offers %v, destroyed %v", f.rented, f.destroyed)
	}
	if !strings.Contains(out.String(), "instance 100 destroyed") {
		t.Fatalf("printed %q", out.String())
	}
}

// An instance that starts is left alone, and a failure that is not a slow
// start (the setup failed) is returned with nothing destroyed.
func TestOnlyASlowStartIsReplaced(t *testing.T) {
	f := &fakeBoxes{}
	r := f.replacer([]vast.Offer{{ID: 2, MachineID: 8}}, io.Discard)
	if id, err := r.run(100); err != nil || id != 100 || len(f.rented)+len(f.destroyed) != 0 {
		t.Fatalf("id %d err %v rented %v destroyed %v", id, err, f.rented, f.destroyed)
	}
	failed := errors.New("the setup failed")
	r.wait = func(int64) error { return failed }
	if _, err := r.run(100); !errors.Is(err, failed) || len(f.rented)+len(f.destroyed) != 0 {
		t.Fatalf("err %v rented %v destroyed %v", err, f.rented, f.destroyed)
	}
}

// IT GIVES UP after replaceTries other hosts, each stuck one destroyed.
func TestReplacingStopsAfterItsTries(t *testing.T) {
	f := &fakeBoxes{stuck: map[int64]bool{100: true, 101: true, 102: true, 103: true, 104: true}}
	var spares []vast.Offer
	for i := int64(0); i < 6; i++ {
		spares = append(spares, vast.Offer{ID: 10 + i, MachineID: 20 + i})
	}
	r := f.replacer(spares, io.Discard)
	_, err := r.run(100)
	if !errors.Is(err, errNotStarted) || !strings.Contains(err.Error(), "no other host") {
		t.Fatalf("err %v", err)
	}
	if len(f.rented) != replaceTries || len(f.destroyed) != replaceTries+1 {
		t.Fatalf("rented %v destroyed %v", f.rented, f.destroyed)
	}
}

// A destroy that fails stops there and names the instance still rented.
func TestAFailedDestroyNamesTheInstance(t *testing.T) {
	f := &fakeBoxes{stuck: map[int64]bool{100: true}}
	r := f.replacer([]vast.Offer{{ID: 2, MachineID: 8}}, io.Discard)
	r.destroy = func(int64) error { return errors.New("vast: 500") }
	_, err := r.run(100)
	if err == nil || !strings.Contains(err.Error(), "hyperscalr rm 100") || len(f.rented) != 0 {
		t.Fatalf("err %v rented %v", err, f.rented)
	}
}

func TestReplaceAfterRefusesAnOffer(t *testing.T) {
	err := run([]string{"up", "--image", "x:1", "--disk", "10", "--offer", "5", "--replace-after", "15m"}, io.Discard)
	if err == nil || !strings.Contains(err.Error(), "--replace-after") {
		t.Fatalf("err %v", err)
	}
}

func TestASpareThatIsGoneIsSkipped(t *testing.T) {
	f := &fakeBoxes{stuck: map[int64]bool{100: true}}
	var out strings.Builder
	r := f.replacer([]vast.Offer{{ID: 7, MachineID: 70}, {ID: 8, MachineID: 80}}, &out)
	rent := r.rent
	r.rent = func(oid int64) (int64, error) {
		if oid == 7 {
			return 0, errors.New("no_such_ask")
		}
		return rent(oid)
	}
	id, err := r.run(100)
	if err != nil || id == 0 || len(f.rented) != 1 || f.rented[0] != 8 {
		t.Fatalf("id %d, err %v, rented offers %v; want offer 8 after 7 was gone", id, err, f.rented)
	}
	if !strings.Contains(out.String(), "offer 7 was not rented") {
		t.Fatalf("said: %q", out.String())
	}
}
