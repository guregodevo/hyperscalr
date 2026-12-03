package main

import (
	"context"
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/guregodevo/hyperscalr/vast"
)

// poolState is what pool up leaves for the next pool up and for pool down:
// the pool it started and the boxes it rented. It is written at each rental,
// before any wait, so an interrupted pool up leaves no box pool down misses.
type poolState struct {
	Addr  string  `json:"addr"`
	Admin string  `json:"admin,omitempty"` // where the ring is changed, when not on Addr (a public pool)
	PID   int     `json:"pid,omitempty"`
	Model string  `json:"model"`
	Slots int     `json:"slots"`
	Boxes []int64 `json:"boxes"`
}

// poolDir is the folder the state and the pool's log are kept in.
var poolDir = func() (string, error) {
	dir, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "hyperscalr"), nil
}

func poolStatePath() (string, error) {
	dir, err := poolDir()
	return filepath.Join(dir, "pool.json"), err
}

func loadPoolState() (poolState, error) {
	var st poolState
	p, err := poolStatePath()
	if err != nil {
		return st, err
	}
	b, err := os.ReadFile(p)
	if errors.Is(err, fs.ErrNotExist) {
		return st, nil
	}
	if err != nil {
		return st, err
	}
	if err := json.Unmarshal(b, &st); err != nil {
		return st, fmt.Errorf("%s: %w", p, err)
	}
	return st, nil
}

func (st poolState) save() error {
	p, err := poolStatePath()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return err
	}
	b, _ := json.MarshalIndent(st, "", " ")
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// poolUp is `hyperscalr pool up`: its arguments, and what it does to the
// account, the boxes and the pool.
type poolUp struct {
	count, slots int
	model, addr  string
	// admin, when set, is where the ring is read and changed: a public
	// pool keeps those routes off addr.
	admin string
	// said, when set, replaces the line of variables for memdoor.
	said string
	// alive is the ids of the account's instances.
	alive func(context.Context) (map[int64]bool, error)
	// serve starts the pool at addr unless one answers there; pid is the
	// process it started, 0 when one was serving already.
	serve func(ctx context.Context, addr string) (pid int, err error)
	// spent, when set, is the dollars the pool's boxes have cost and the
	// ceiling: at it nothing is rented.
	spent func() (cost, ceiling float64)
	// rent rents n boxes that start memdoorllm: rented at each rental, each when
	// a box's setup is done or has failed.
	rent func(ctx context.Context, n int, rented func(int64), each func(int64, error)) error
	// wait is a box rented earlier, until its setup is done.
	wait func(ctx context.Context, id int64) error
	// add puts a box whose memdoorllm answers in the pool's ring.
	add func(ctx context.Context, id int64) error
	out io.Writer
}

func (u poolUp) run(ctx context.Context) error {
	st, err := loadPoolState()
	if err != nil {
		return err
	}
	if len(st.Boxes) > 0 && (st.Model != u.model || st.Slots != u.slots || st.Addr != u.addr) {
		return fmt.Errorf("the pool has %d boxes serving %s with %d slots on %s: `hyperscalr pool down` first, or pool up with those", len(st.Boxes), st.Model, st.Slots, st.Addr)
	}
	alive, err := u.alive(ctx)
	if err != nil {
		return err
	}
	kept := st.Boxes[:0]
	for _, id := range st.Boxes {
		if alive[id] {
			kept = append(kept, id)
		} else {
			fmt.Fprintf(u.out, "instance %d is gone: dropped from the pool\n", id)
		}
	}
	st.Boxes, st.Model, st.Slots, st.Addr, st.Admin = kept, u.model, u.slots, u.addr, u.admin
	pid, err := u.serve(ctx, u.addr)
	if err != nil {
		return err
	}
	if pid != 0 {
		st.PID = pid
	}
	if err := st.save(); err != nil {
		return err
	}

	serving := 0
	var out []string
	join := func(id int64, err error) {
		if err == nil && id != 0 {
			err = u.add(ctx, id)
		}
		switch {
		case err == nil:
			serving++
		case id == 0:
			out = append(out, fmt.Sprintf("a box was not rented again: %v", err))
		default:
			out = append(out, fmt.Sprintf("instance %d is not in the pool: %v", id, err))
		}
	}
	for _, id := range st.Boxes {
		join(id, u.wait(ctx, id))
	}
	var rentErr error
	atCeiling := false
	if u.spent != nil && u.count > serving {
		if cost, ceiling := u.spent(); ceiling > 0 && cost >= ceiling {
			atCeiling = true
			out = append(out, fmt.Sprintf("$%.2f spent of --max-spend $%.2f: no box is rented (`hyperscalr pool down` ends this pool and its count)", cost, ceiling))
		}
	}
	if missing := u.count - serving; missing > 0 && !atCeiling {
		rentErr = u.rent(ctx, missing, func(id int64) {
			st.Boxes = append(st.Boxes, id)
			if err := st.save(); err != nil {
				fmt.Fprintf(u.out, "instance %d is not recorded, pool down will not destroy it: %v\n", id, err)
			}
		}, join)
	}

	fmt.Fprintf(u.out, "\npool on http://%s: %d of %d boxes serve %s\n", u.addr, serving, u.count, u.model)
	for _, l := range out {
		fmt.Fprintln(u.out, l)
	}
	if rentErr != nil {
		fmt.Fprintf(u.out, "renting stopped: %v\npool up again waits on the boxes already rented\n", rentErr)
	}
	if serving == 0 {
		return errors.New("no box serves; `hyperscalr pool down` destroys what was rented")
	}
	if u.said != "" {
		fmt.Fprintln(u.out, u.said)
	} else {
		fmt.Fprintf(u.out, "export AI_GATEWAY_BASE_URL=http://%s/v1 AI_GATEWAY_API=chat AI_GATEWAY_TOKEN=unused MEMDOOR_MODEL=%s\n", u.addr, u.model)
	}
	fmt.Fprintln(u.out, "`hyperscalr pool down` destroys the boxes and stops the pool")
	return nil
}

// poolUpCmd reads pool up's arguments and runs it on vast.ai.
func poolUpCmd(ctx context.Context, c *vast.Client, args []string, out io.Writer) error {
	flags := flag.NewFlagSet("pool up", flag.ContinueOnError)
	o := upOpts{with: "memdoorllm", wait: true}
	o.f.register(flags)
	o.want.register(flags)
	count := flags.Int("count", 1, "boxes the pool has when this returns")
	addr := flags.String("addr", strings.TrimPrefix(defaultPool, "http://"), "address the pool serves on")
	idle := flags.Duration("idle", 0, "destroy a box that had no run for this long (0: never)")
	public := flags.Bool("public", false, "the boxes face the internet: each maps memdoorllm's port, answers only a grant this endpoint signed, and the pool is started with --auth --redirect (API keys: hyperscalr apikey add)")
	admin := flags.String("admin", "127.0.0.1:18901", "with --public: address of the routes that change the ring")
	usageURL := flags.String("usage-url", "", "with --public: where the boxes post what each call cost, this endpoint's address as they reach it (https://HOST/v1/usage); none: no report")
	pack := flags.Bool("pack", false, "the pool fills a box to its slots before using the next (pool serve --pack)")
	maxSpend := flags.Float64("max-spend", 0, "dollars the pool's boxes may cost in all; at it no new run is placed and each box is destroyed when its runs end (0: no ceiling)")
	flags.DurationVar(&o.readyTimeout, "ready-timeout", time.Hour, "how long to wait for a box's setup")
	flags.DurationVar(&o.replaceAfter, "replace-after", 0, "destroy a box not running after this long and rent the next cheapest match on another host, up to "+fmt.Sprint(replaceTries)+" times (0: wait on the first)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *count < 1 {
		return errors.New("--count must be at least 1")
	}
	if o.f.bid {
		return errors.New("pool up rents on demand: a bid box is taken back mid-run")
	}
	if o.want.Slots == 0 {
		o.want.Slots = 1
	}
	if o.want.Model == "" {
		return errors.New("hyperscalr pool up --count N --model M [--slots S] [filters]: name the model")
	}
	// A setup outlasts the command's own limit; each wait has its own.
	ctx = context.WithoutCancel(ctx)
	ring, said := *addr, ""
	if *public {
		env, err := publicBoxEnv(*usageURL)
		if err != nil {
			return err
		}
		o.boxEnv = env
		ring = *admin
		said = fmt.Sprintf("an API key for each client: hyperscalr apikey add NAME\nexport AI_GATEWAY_BASE_URL=http://%s/v1 AI_GATEWAY_API=chat AI_GATEWAY_TOKEN=<key> MEMDOOR_MODEL=%s", *addr, o.want.Model)
	} else if *usageURL != "" {
		return errors.New("--usage-url needs --public")
	}
	u := poolUp{
		count: *count, slots: o.want.Slots, model: o.want.Model, addr: *addr, out: out, said: said, admin: adminOf(*public, *admin),
		alive: func(ctx context.Context) (map[int64]bool, error) { return instanceIDs(ctx, c) },
		serve: func(ctx context.Context, addr string) (int, error) {
			var args []string
			if *public {
				args = append(args, "--auth", "--redirect", "--admin", *admin)
			}
			if *pack {
				args = append(args, "--pack")
			}
			if *idle > 0 {
				args = append(args, "--act", "--min", "0", "--idle", idle.String())
			}
			if *maxSpend > 0 {
				args = append(args, "--max-spend", fmt.Sprint(*maxSpend))
			}
			return startPool(ctx, addr, ring, args, out)
		},
		spent: func() (float64, float64) {
			cost := 0.0
			for _, c := range newVastRenter(c).cost {
				cost += c
			}
			return cost, *maxSpend
		},
		rent: func(ctx context.Context, n int, rented func(int64), each func(int64, error)) error {
			r := o
			r.count, r.rented, r.each = n, rented, each
			return rentBoxes(ctx, c, r, out)
		},
		wait: func(ctx context.Context, id int64) error {
			return waitInstance(ctx, c, id, true, o.readyTimeout, 0, out)
		},
		add: func(ctx context.Context, id int64) error {
			tunnel := func() (string, error) { return sshTunnel(ctx, c, id, memdoorllmPort) }
			at, host := "", ""
			if *public {
				in, err := c.Instance(ctx, id)
				if err != nil {
					return err
				}
				if at = in.Endpoint(fmt.Sprintf("%d/tcp", memdoorllmPort)); at == "" {
					return fmt.Errorf("vast.ai mapped no public port to memdoorllm's %d", memdoorllmPort)
				}
				host = in.Label
			}
			return addBox(ctx, "http://"+ring, fmt.Sprint(id), o.want.Slots, at, host, tunnel, out)
		},
	}
	return u.run(ctx)
}

// startPool starts `hyperscalr pool serve` on addr in a process of its own,
// unless a pool answers there. The process outlives this command; its
// output goes to pool.log beside the state.
// ring is where the pool's ring is read: addr, or a public pool's admin
// address.
func startPool(ctx context.Context, addr, ring string, args []string, out io.Writer) (int, error) {
	if _, err := fetchRing(ctx, "http://"+ring); err == nil {
		fmt.Fprintf(out, "pool already serving on http://%s\n", addr)
		return 0, nil
	}
	exe, err := os.Executable()
	if err != nil {
		return 0, err
	}
	dir, err := poolDir()
	if err != nil {
		return 0, err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return 0, err
	}
	logPath := filepath.Join(dir, "pool.log")
	logFile, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return 0, err
	}
	defer logFile.Close()
	cmd := exec.Command(exe, append([]string{"pool", "serve", "--addr", addr}, args...)...)
	cmd.Stdout, cmd.Stderr = logFile, logFile
	detach(cmd)
	if err := cmd.Start(); err != nil {
		return 0, err
	}
	pid := cmd.Process.Pid
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	for deadline := time.Now().Add(15 * time.Second); time.Now().Before(deadline); {
		if _, err := fetchRing(ctx, "http://"+ring); err == nil {
			fmt.Fprintf(out, "pool serving on http://%s (pid %d, log %s)\n", addr, pid, logPath)
			return pid, nil
		}
		select {
		case err := <-exited:
			return 0, fmt.Errorf("the pool did not start on %s: %v (see %s)", addr, err, logPath)
		case <-time.After(200 * time.Millisecond):
		}
	}
	cmd.Process.Kill()
	return 0, fmt.Errorf("the pool did not answer on %s within 15s (see %s)", addr, logPath)
}

// poolDown is `hyperscalr pool down`: every box pool up rented is destroyed
// and the pool it started is stopped. A box that could not be destroyed
// stays in the state, for the next pool down.
type poolDown struct {
	alive   func(context.Context) (map[int64]bool, error)
	destroy func(ctx context.Context, id int64) error
	// stop ends the pool process pool up started.
	stop func(ctx context.Context, st poolState) error
	out  io.Writer
}

func (d poolDown) run(ctx context.Context) error {
	st, err := loadPoolState()
	if err != nil {
		return err
	}
	if st.Addr == "" && len(st.Boxes) == 0 {
		fmt.Fprintln(d.out, "no pool: nothing to destroy")
		return nil
	}
	alive, err := d.alive(ctx)
	if err != nil {
		return err
	}
	var errs []error
	left := []int64{}
	for _, id := range st.Boxes {
		if !alive[id] {
			fmt.Fprintf(d.out, "instance %d was gone already\n", id)
			continue
		}
		if err := d.destroy(ctx, id); err != nil {
			errs = append(errs, fmt.Errorf("instance %d is still rented: %w (hyperscalr rm %d)", id, err, id))
			left = append(left, id)
			continue
		}
		fmt.Fprintf(d.out, "instance %d destroyed\n", id)
	}
	if err := d.stop(ctx, st); err != nil {
		errs = append(errs, err)
	} else {
		st.PID = 0
	}
	if len(errs) > 0 {
		st.Boxes = left
		return errors.Join(append(errs, st.save())...)
	}
	p, err := poolStatePath()
	if err != nil {
		return err
	}
	if sp, err := spendPath(); err == nil {
		os.Remove(sp) // the ceiling counts one pool: the next starts at $0
	}
	if rp, err := ringPath(); err == nil {
		os.Remove(rp) // its boxes are destroyed: nothing to read back
	}
	return os.Remove(p)
}

// stopPool kills the pool process pool up started, when a pool still
// answers on its address. With none answering, the pid may be another
// program's by now and is left alone.
func stopPool(ctx context.Context, st poolState, out io.Writer) error {
	if st.PID == 0 {
		return nil
	}
	ring := st.Addr
	if st.Admin != "" {
		ring = st.Admin
	}
	if _, err := fetchRing(ctx, "http://"+ring); err != nil {
		fmt.Fprintf(out, "the pool on http://%s was stopped already\n", st.Addr)
		return nil
	}
	p, err := os.FindProcess(st.PID)
	if err == nil {
		err = p.Kill()
	}
	if err != nil {
		return fmt.Errorf("the pool (pid %d) is still running: %w", st.PID, err)
	}
	fmt.Fprintf(out, "pool on http://%s stopped\n", st.Addr)
	return nil
}

func poolDownCmd(ctx context.Context, c *vast.Client, args []string, out io.Writer) error {
	if len(args) > 0 {
		return errors.New("hyperscalr pool down takes no argument: it destroys the boxes pool up rented")
	}
	d := poolDown{
		out:     out,
		alive:   func(ctx context.Context) (map[int64]bool, error) { return instanceIDs(ctx, c) },
		destroy: c.Destroy,
		stop:    func(ctx context.Context, st poolState) error { return stopPool(ctx, st, out) },
	}
	return d.run(ctx)
}

// instanceIDs is the ids of the account's instances.
func instanceIDs(ctx context.Context, c *vast.Client) (map[int64]bool, error) {
	is, err := c.Instances(ctx)
	m := map[int64]bool{}
	for _, i := range is {
		m[i.ID] = true
	}
	return m, err
}

func adminOf(public bool, admin string) string {
	if public {
		return admin
	}
	return ""
}

// publicBoxEnv is what each box of a public pool is started with, from its
// label: memdoorllm's port mapped to the internet, the endpoint's grant key,
// the box's name in its grants, and, with usageURL, where and with what
// key it reports usage. The recipe reads them from PID 1's environment.
func publicBoxEnv(usageURL string) (func(label string) map[string]string, error) {
	priv, err := grantKey()
	if err != nil {
		return nil, err
	}
	pub := enc(priv.Public().(ed25519.PublicKey))
	var master []byte
	if usageURL != "" {
		if u, err := url.Parse(usageURL); err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return nil, errors.New("--usage-url is http(s)://HOST/v1/usage")
		}
		if master, err = usageMaster(); err != nil {
			return nil, err
		}
	}
	return func(label string) map[string]string {
		env := map[string]string{
			fmt.Sprintf("-p %d:%d", memdoorllmPort, memdoorllmPort): "1",
			"MEMDOORLLM_GRANT_KEY":  pub,
			"MEMDOORLLM_GRANT_HOST": label,
		}
		if master != nil {
			env["MEMDOORLLM_USAGE_URL"], env["MEMDOORLLM_USAGE_KEY"] = usageURL, hostUsageKey(master, label)
		}
		return env
	}, nil
}
