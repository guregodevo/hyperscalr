package main

import (
	"bytes"
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
)

// fakeAccount is an account whose boxes pool up rents and pool down
// destroys, with no vast.ai, ssh or pool process.
type fakeAccount struct {
	next     int64
	alive    map[int64]bool
	failing  map[int64]bool // boxes whose setup fails
	rented   []int64
	added    []int64
	served   int
	out      bytes.Buffer
	destroys []int64
}

func newAccount(t *testing.T) *fakeAccount {
	t.Helper()
	dir := t.TempDir()
	old := poolDir
	poolDir = func() (string, error) { return dir, nil }
	t.Cleanup(func() { poolDir = old })
	return &fakeAccount{next: 100, alive: map[int64]bool{}, failing: map[int64]bool{}}
}

func (a *fakeAccount) setup(id int64) error {
	if a.failing[id] {
		return errors.New("the setup failed")
	}
	return nil
}

func (a *fakeAccount) up(count int, model string, slots int) error {
	a.out.Reset()
	u := poolUp{
		count: count, slots: slots, model: model, addr: "127.0.0.1:18900", out: &a.out,
		alive: func(context.Context) (map[int64]bool, error) { return a.alive, nil },
		serve: func(context.Context, string) (int, error) { a.served++; return 4242, nil },
		rent: func(_ context.Context, n int, rented func(int64), each func(int64, error)) error {
			var ids []int64
			for i := 0; i < n; i++ {
				a.next++
				a.alive[a.next] = true
				a.rented = append(a.rented, a.next)
				rented(a.next)
				ids = append(ids, a.next)
			}
			for _, id := range ids {
				each(id, a.setup(id))
			}
			return nil
		},
		wait: func(_ context.Context, id int64) error { return a.setup(id) },
		add:  func(_ context.Context, id int64) error { a.added = append(a.added, id); return nil },
	}
	return u.run(context.Background())
}

func (a *fakeAccount) down(destroyErr map[int64]error) error {
	a.out.Reset()
	d := poolDown{
		out:   &a.out,
		alive: func(context.Context) (map[int64]bool, error) { return a.alive, nil },
		destroy: func(_ context.Context, id int64) error {
			if err := destroyErr[id]; err != nil {
				return err
			}
			delete(a.alive, id)
			a.destroys = append(a.destroys, id)
			return nil
		},
		stop: func(context.Context, poolState) error { return nil },
	}
	return d.run(context.Background())
}

func TestPoolUpTwiceRentsOnceAndALargerCountRentsTheDifference(t *testing.T) {
	a := newAccount(t)
	for i := 0; i < 2; i++ {
		if err := a.up(2, "M", 2); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Equal(a.rented, []int64{101, 102}) {
		t.Fatalf("rented %v, want two boxes once", a.rented)
	}
	if !strings.Contains(a.out.String(), "2 of 2 boxes serve M") ||
		!strings.Contains(a.out.String(), "export AI_GATEWAY_BASE_URL=http://127.0.0.1:18900/v1 AI_GATEWAY_API=chat AI_GATEWAY_TOKEN=unused MEMDOOR_MODEL=M") {
		t.Fatalf("second pool up said:\n%s", a.out.String())
	}
	if err := a.up(3, "M", 2); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a.rented, []int64{101, 102, 103}) {
		t.Fatalf("rented %v, want one more", a.rented)
	}
	st, _ := loadPoolState()
	if !slices.Equal(st.Boxes, []int64{101, 102, 103}) || st.PID != 4242 || st.Model != "M" || st.Slots != 2 {
		t.Fatalf("state: %+v", st)
	}
}

func TestPoolUpNamesABoxWhoseSetupFailsAndTheOthersServe(t *testing.T) {
	a := newAccount(t)
	a.failing[102] = true
	if err := a.up(2, "M", 1); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a.added, []int64{101}) {
		t.Fatalf("added %v, want only the box whose setup was done", a.added)
	}
	said := a.out.String()
	if !strings.Contains(said, "1 of 2 boxes serve M") || !strings.Contains(said, "instance 102 is not in the pool: the setup failed") {
		t.Fatalf("pool up said:\n%s", said)
	}
	st, _ := loadPoolState()
	if !slices.Equal(st.Boxes, []int64{101, 102}) {
		t.Fatalf("state %v: the failed box must stay for pool down to destroy", st.Boxes)
	}
}

func TestPoolUpWithNoBoxServingIsAnError(t *testing.T) {
	a := newAccount(t)
	a.failing[101] = true
	if err := a.up(1, "M", 1); err == nil {
		t.Fatal("no box serves and pool up returned nil")
	}
}

func TestPoolUpRefusesAnotherModelWhileBoxesAreRented(t *testing.T) {
	a := newAccount(t)
	if err := a.up(1, "M", 1); err != nil {
		t.Fatal(err)
	}
	err := a.up(1, "N", 1)
	if err == nil || !strings.Contains(err.Error(), "pool down") {
		t.Fatalf("another model: %v", err)
	}
	if len(a.rented) != 1 {
		t.Fatalf("rented %v", a.rented)
	}
}

func TestPoolUpDropsABoxThatIsGoneAndRentsAnother(t *testing.T) {
	a := newAccount(t)
	if err := a.up(2, "M", 1); err != nil {
		t.Fatal(err)
	}
	delete(a.alive, 101)
	if err := a.up(2, "M", 1); err != nil {
		t.Fatal(err)
	}
	st, _ := loadPoolState()
	if !slices.Equal(st.Boxes, []int64{102, 103}) {
		t.Fatalf("state %v, want the gone box dropped and one rented", st.Boxes)
	}
}

func TestPoolDownDestroysEveryBoxAndForgetsThePool(t *testing.T) {
	a := newAccount(t)
	a.failing[102] = true
	a.alive[7] = true // a box pool up did not rent
	if err := a.up(2, "M", 1); err != nil {
		t.Fatal(err)
	}
	delete(a.alive, 101) // destroyed by hand meanwhile
	if err := a.down(nil); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a.destroys, []int64{102}) || !a.alive[7] {
		t.Fatalf("destroyed %v, alive %v", a.destroys, a.alive)
	}
	p, _ := poolStatePath()
	if _, err := os.Stat(p); !os.IsNotExist(err) {
		t.Fatalf("state file left: %v", err)
	}
	if err := a.down(nil); err != nil || !strings.Contains(a.out.String(), "no pool") {
		t.Fatalf("second pool down: %v %q", err, a.out.String())
	}
}

func TestPoolDownKeepsABoxItCouldNotDestroy(t *testing.T) {
	a := newAccount(t)
	if err := a.up(2, "M", 1); err != nil {
		t.Fatal(err)
	}
	err := a.down(map[int64]error{102: errors.New("vast.ai said no")})
	if err == nil || !strings.Contains(err.Error(), "instance 102 is still rented") {
		t.Fatalf("pool down: %v", err)
	}
	st, _ := loadPoolState()
	if !slices.Equal(st.Boxes, []int64{102}) {
		t.Fatalf("state %v, want the box left for the next pool down", st.Boxes)
	}
	if err := a.down(nil); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a.destroys, []int64{101, 102}) {
		t.Fatalf("destroyed %v", a.destroys)
	}
}

func TestPoolUpAtTheCeilingRentsNothing(t *testing.T) {
	a := newAccount(t)
	u := poolUp{
		count: 1, slots: 1, model: "M", addr: "x", out: &a.out,
		alive: func(context.Context) (map[int64]bool, error) { return a.alive, nil },
		serve: func(context.Context, string) (int, error) { return 1, nil },
		spent: func() (float64, float64) { return 2.5, 2 },
		rent: func(context.Context, int, func(int64), func(int64, error)) error {
			t.Fatal("a box was rented at the ceiling")
			return nil
		},
	}
	if err := u.run(context.Background()); err == nil || !strings.Contains(a.out.String(), "$2.50 spent of --max-spend $2.00") {
		t.Fatalf("pool up at the ceiling: %v\n%s", err, a.out.String())
	}
}

func TestAPublicBoxIsStartedWithItsOwnNameAndUsageKey(t *testing.T) {
	newAccount(t)
	env, err := publicBoxEnv("https://endpoint.example/v1/usage")
	if err != nil {
		t.Fatal(err)
	}
	a, b := env("hyperscalr-aaa"), env("hyperscalr-bbb")
	master, _ := usageMaster()
	if a["-p 8093:8093"] != "1" || a["MEMDOORLLM_GRANT_HOST"] != "hyperscalr-aaa" || a["MEMDOORLLM_USAGE_URL"] != "https://endpoint.example/v1/usage" {
		t.Fatalf("box a: %v", a)
	}
	if a["MEMDOORLLM_GRANT_KEY"] == "" || a["MEMDOORLLM_GRANT_KEY"] != b["MEMDOORLLM_GRANT_KEY"] {
		t.Fatalf("the grant key is the endpoint's, the same on every box: %q %q", a["MEMDOORLLM_GRANT_KEY"], b["MEMDOORLLM_GRANT_KEY"])
	}
	if a["MEMDOORLLM_USAGE_KEY"] != hostUsageKey(master, "hyperscalr-aaa") || a["MEMDOORLLM_USAGE_KEY"] == b["MEMDOORLLM_USAGE_KEY"] {
		t.Fatal("each box has its own usage key, the one the ledger checks its reports with")
	}
	none, _ := publicBoxEnv("")
	if _, ok := none("x")["MEMDOORLLM_USAGE_URL"]; ok {
		t.Fatal("no --usage-url: the box is told to report")
	}
	if _, err := publicBoxEnv("endpoint.example"); err == nil {
		t.Fatal("a usage address with no scheme was taken")
	}
}
