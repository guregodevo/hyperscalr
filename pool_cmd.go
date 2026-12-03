package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/tls"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os/exec"
	"strconv"
	"text/tabwriter"
	"time"

	"github.com/guregodevo/hyperscalr/pool"
	"github.com/guregodevo/hyperscalr/vast"
)

// poolCmd is `hyperscalr pool up|down|serve|ls|add|drain|remove`: the ring memdoor asks
// for a box per run, and its scale loop. The ring is in memory for now.
func poolCmd(ctx context.Context, c *vast.Client, args []string, out io.Writer) error {
	if len(args) == 0 {
		return fmt.Errorf("hyperscalr pool up|down|serve|ls|add|drain|remove")
	}
	switch args[0] {
	case "up":
		return poolUpCmd(ctx, c, args[1:], out)
	case "down":
		return poolDownCmd(ctx, c, args[1:], out)
	case "serve":
		fs := flag.NewFlagSet("pool serve", flag.ContinueOnError)
		addr := fs.String("addr", "127.0.0.1:18900", "address to serve the ring on")
		min := fs.Int("min", 1, "fewest boxes")
		max := fs.Int("max", 4, "most boxes")
		idle := fs.Duration("idle", 15*time.Minute, "drain a box idle this long")
		every := fs.Duration("every", 30*time.Second, "how often the scale policy runs")
		act := fs.Bool("act", false, "destroy a box idle for --idle, above --min; without it the loop only logs (it does not rent: pool up does)")
		auth := fs.Bool("auth", false, "a request needs an API key (hyperscalr apikey add); the routes that change the ring move to --admin")
		admin := fs.String("admin", "127.0.0.1:18901", "with --auth: address of the routes that change the ring (pool add, pool ls --pool http://ADDR)")
		keyRate := fs.Int("key-rate", 0, "with --auth: chat calls a minute each key may make; past it 429 with Retry-After (0: no limit)")
		keyConcurrent := fs.Int("key-concurrent", 0, "with --auth: chat calls each key may have in flight; past it 429 (0: no limit)")
		tlsCert := fs.String("tls-cert", "", "with --auth: the certificate chain file; --addr then serves HTTPS only")
		tlsKey := fs.String("tls-key", "", "with --auth: the certificate's key file")
		redirect := fs.Bool("redirect", false, "with --auth: a chat call for a box with a public address (pool add --public) is answered with 307 to that address and a signed grant; the reply does not pass through the pool")
		grantTTL := fs.Duration("grant-ttl", time.Minute, "with --redirect: how long a grant is good to start a call")
		grantMax := fs.Int("grant-max-tokens", 0, "with --redirect: cap on a call's output tokens, written in its grant (0: none)")
		state := fs.Bool("state", false, "keep the boxes and the runs in ring.json and read them back at start; a box gone from vast.ai is dropped")
		maxSpend := fs.Float64("max-spend", 0, "dollars the pool's boxes may cost in all, from vast.ai's $/h and start time; at it no new run is placed (429) and each box is destroyed when its runs end (0: no ceiling)")
		pack := fs.Bool("pack", false, "fill a box to its slots (pool add --slots) before using the next; calls past a box's slots wait in the pool")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if *maxSpend < 0 {
			return errors.New("--max-spend is dollars, above 0")
		}
		srv := pool.NewServer(pool.New(0, 0))
		if *pack {
			srv.Pack()
		}
		if *state {
			if err := keepRing(ctx, srv, func(ctx context.Context) (map[int64]bool, error) { return instanceIDs(ctx, c) }, out); err != nil {
				return err
			}
		}
		// The loop outlives the command's own limit: it runs as long as the pool.
		go pool.Loop(context.WithoutCancel(ctx), srv, pool.Policy{Min: *min, Max: *max, IdleFor: *idle, MaxSpend: *maxSpend},
			newVastRenter(c), *every, *act, func(f string, a ...any) { log.Printf(f, a...) })
		fmt.Fprintf(out, "pool serving on http://%s (scale every %s, act %v, pack %v, max spend $%.2f)\n", *addr, *every, *act, *pack, *maxSpend)
		if !*auth {
			if *keyRate != 0 || *keyConcurrent != 0 || *tlsCert != "" || *tlsKey != "" || *redirect {
				return errors.New("--key-rate, --key-concurrent, --tls-cert, --tls-key and --redirect need --auth")
			}
			return (&http.Server{Addr: *addr, Handler: srv.Handler()}).ListenAndServe()
		}
		if *keyRate < 0 || *keyConcurrent < 0 {
			return errors.New("--key-rate and --key-concurrent: 0 or more")
		}
		if (*tlsCert == "") != (*tlsKey == "") {
			return errors.New("--tls-cert and --tls-key go together")
		}
		keys, err := openKeyring()
		if err != nil {
			return err
		}
		srv.RequireKey(keys.check)
		srv.Limit(pool.Limits{PerMinute: *keyRate, Concurrent: *keyConcurrent})
		if *redirect {
			priv, err := grantKey()
			if err != nil {
				return err
			}
			if *grantTTL < time.Second || *grantMax < 0 {
				return errors.New("--grant-ttl: at least 1s; --grant-max-tokens: 0 or more")
			}
			ledger, err := openLedger()
			if err != nil {
				return err
			}
			srv.TakeUsage(ledger)
			srv.Redirect(func(c pool.Call) (string, error) { return grantURL(priv, c, time.Now().Add(*grantTTL), *grantMax) })
			fmt.Fprintf(out, "redirecting to boxes with a public address; grants signed with %s (hyperscalr grant pubkey)\n", enc(priv.Public().(ed25519.PublicKey)))
		}
		api := &http.Server{Addr: *addr, Handler: srv.API()}
		scheme := "http"
		if *tlsCert != "" {
			certs := &certFiles{cert: *tlsCert, key: *tlsKey}
			if _, err := certs.get(nil); err != nil {
				return err
			}
			api.TLSConfig = &tls.Config{GetCertificate: certs.get, MinVersion: tls.VersionTLS12}
			scheme = "https"
		}
		fmt.Fprintf(out, "API keys required on %s://%s; pool add and pool ls: --pool http://%s\n", scheme, *addr, *admin)
		failed := make(chan error, 2)
		go func() { failed <- (&http.Server{Addr: *admin, Handler: srv.Admin()}).ListenAndServe() }()
		go func() {
			if api.TLSConfig != nil {
				failed <- api.ListenAndServeTLS("", "")
				return
			}
			failed <- api.ListenAndServe()
		}()
		return <-failed
	case "add":
		fs := flag.NewFlagSet("pool add", flag.ContinueOnError)
		poolURL := fs.String("pool", defaultPool, "the pool's address")
		remote := fs.Int("port", 8093, "memdoorllm's port on the box")
		public := fs.String("public", "", "the address clients reach this box's memdoorllm at (https://host:port), for pool serve --redirect; one id only")
		host := fs.String("host", "", "with --public: the box's name in its grants and usage reports (MEMDOORLLM_GRANT_HOST on the box; default: the id)")
		slots := fs.Int("slots", 0, "requests the box's memdoorllm decodes together (MEMDOORLLM_PARALLEL), for pool serve --pack (default 1)")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if fs.NArg() == 0 {
			return errors.New("hyperscalr pool add ID... [--pool URL] [--port 8093]")
		}
		// Every id is read before any box is added: a flag after the ids
		// (`pool add ID --pool URL`) is not a flag to Go, and the box went
		// to the default pool before the error.
		ids := make([]int64, 0, fs.NArg())
		for _, a := range fs.Args() {
			id, err := strconv.ParseInt(a, 10, 64)
			if err != nil {
				return fmt.Errorf("instance id %q is not a number; flags go before the ids", a)
			}
			ids = append(ids, id)
		}
		if *public != "" {
			if u, err := url.Parse(*public); err != nil || (u.Scheme != "https" && u.Scheme != "http") || u.Host == "" || len(ids) != 1 {
				return errors.New("--public is one box's address, http(s)://host:port, with one id")
			}
		}
		for i, a := range fs.Args() {
			id := ids[i]
			tunnel := func() (string, error) { return sshTunnel(ctx, c, id, *remote) }
			if err := addBox(ctx, *poolURL, a, *slots, *public, *host, tunnel, out); err != nil {
				return err
			}
		}
		return nil
	case "ls":
		fs := flag.NewFlagSet("pool ls", flag.ContinueOnError)
		poolURL := fs.String("pool", defaultPool, "the pool's address")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		return poolLs(ctx, *poolURL, out)
	}
	return fmt.Errorf("hyperscalr pool %s: not yet", args[0])
}

const defaultPool = "http://127.0.0.1:18900"

// healthWithin is how long pool add waits for a new box's memdoorllm to answer.
var healthWithin = 30 * time.Second

// addBox opens the way to a box's memdoorllm, checks memdoorllm answers, and adds the
// box to the pool's ring under its instance id.
// A box already in the ring whose memdoorllm answers is left as it is: adding it
// again is a no-op. One whose endpoint no longer answers gets a new tunnel.
func addBox(ctx context.Context, poolURL, id string, slots int, public, host string, tunnel func() (string, error), out io.Writer) error {
	st, err := fetchRing(ctx, poolURL)
	if err != nil {
		return err
	}
	for _, m := range st.Members {
		if m.ID == id && m.Slots == slots && m.Public == public && m.Host == host && waitHealth(ctx, m.Endpoint, 0) == nil {
			fmt.Fprintf(out, "instance %s already in the pool: %s\n", id, m.Endpoint)
			return nil
		}
	}
	endpoint, err := tunnel()
	if err != nil {
		return fmt.Errorf("instance %s: %w", id, err)
	}
	if err := waitHealth(ctx, endpoint, healthWithin); err != nil {
		return fmt.Errorf("instance %s: memdoorllm does not answer at %s: %w (is memdoorllm serve running on the box?)", id, endpoint, err)
	}
	body, _ := json.Marshal(pool.Member{ID: id, Endpoint: endpoint, ProviderID: "box-" + id, Slots: slots, Public: public, Host: host})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, poolURL+"/add", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("the pool at %s: %w (hyperscalr pool serve)", poolURL, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("the pool refused instance %s: %s %s", id, resp.Status, bytes.TrimSpace(b))
	}
	fmt.Fprintf(out, "instance %s added: %s\n", id, endpoint)
	return nil
}

func waitHealth(ctx context.Context, endpoint string, within time.Duration) error {
	deadline := time.Now().Add(within)
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint+"/health", nil)
		if err != nil {
			return err
		}
		resp, err := http.DefaultClient.Do(req)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
			err = fmt.Errorf("/health: %s", resp.Status)
		}
		if time.Now().After(deadline) {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Second):
		}
	}
}

// sshTunnel forwards a free local port to the box's memdoorllm port over the
// instance's ssh address. ssh -f stays in the background once the forward
// is up; the tunnel outlives this command.
func sshTunnel(ctx context.Context, c *vast.Client, id int64, remote int) (string, error) {
	in, err := c.Instance(ctx, id)
	if err != nil {
		return "", err
	}
	host, port, ok := in.SSH()
	if !ok || !in.Running() {
		return "", fmt.Errorf("not running with an ssh address (state %s)", in.ActualStatus)
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	local := l.Addr().(*net.TCPAddr).Port
	l.Close()
	cmd := exec.CommandContext(ctx, "ssh", "-f", "-N",
		"-o", "ExitOnForwardFailure=yes", "-o", "StrictHostKeyChecking=accept-new",
		"-o", "ServerAliveInterval=30", "-o", "LogLevel=ERROR",
		"-L", fmt.Sprintf("%d:127.0.0.1:%d", local, remote), "-p", port, "root@"+host)
	if b, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("ssh tunnel: %w: %s", err, bytes.TrimSpace(b))
	}
	return fmt.Sprintf("http://127.0.0.1:%d", local), nil
}

type ringState struct {
	Members []pool.Member     `json:"members"`
	Runs    []json.RawMessage `json:"runs"`
}

func fetchRing(ctx context.Context, poolURL string) (ringState, error) {
	var st ringState
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, poolURL+"/ring", nil)
	if err != nil {
		return st, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return st, fmt.Errorf("the pool at %s: %w (hyperscalr pool serve)", poolURL, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return st, fmt.Errorf("the pool at %s: /ring %s", poolURL, resp.Status)
	}
	return st, json.NewDecoder(resp.Body).Decode(&st)
}

func poolLs(ctx context.Context, poolURL string, out io.Writer) error {
	st, err := fetchRing(ctx, poolURL)
	if err != nil {
		return err
	}
	w := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "ID\tENDPOINT\tACTIVE\tSLOTS\tDRAINING")
	for _, m := range st.Members {
		fmt.Fprintf(w, "%s\t%s\t%d\t%d\t%v\n", m.ID, m.Endpoint, m.Active, max(m.Slots, 1), m.Draining)
	}
	w.Flush()
	fmt.Fprintf(out, "%d boxes, %d runs placed\n", len(st.Members), len(st.Runs))
	return nil
}
