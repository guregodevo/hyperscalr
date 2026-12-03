package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os/exec"
	"strings"

	"github.com/guregodevo/hyperscalr/vast"
)

func (p *pins) register(fs *flag.FlagSet) {
	fs.StringVar(&p.MemdoorllmRef, "memdoorllm-ref", "", "with memdoorllm: the branch, tag or commit built, or latest for the latest release (default main)")
	fs.StringVar(&p.Model, "model", "", "with memdoorllm: the mlx-community model (default Qwen3.8-27B-4bit)")
	fs.StringVar(&p.ModelRev, "model-rev", "", "with memdoorllm: the model's revision (default main)")
	fs.StringVar(&p.Memdoor, "memdoor", "", "with memdoor: the release tag (default latest)")
	fs.DurationVar(&p.Guard, "guard", defaultGuard, "with --slots: the box destroys itself after this long with no model call, whatever the pool and this host do (0: no guard)")
	fs.IntVar(&p.Slots, "slots", 0, "with memdoorllm: start memdoorllm on the box with this many requests decoded together, on port "+fmt.Sprint(memdoorllmPort)+"; ready once it answers (default 0: installed, not started)")
}

// pinnedScript resolves want for with, says what will be installed and how
// to ask for the same again, and writes the setup script.
func pinnedScript(ctx context.Context, with string, want pins, out io.Writer) (string, error) {
	names := split(with)
	p, err := resolvePins(ctx, names, want)
	if err != nil {
		return "", err
	}
	s, err := setupScript(names, p)
	if err != nil {
		return "", err
	}
	if p.MemdoorllmCommit != "" {
		how := "built on the box"
		if p.MemdoorllmRelease != "" {
			how = "the release's CUDA build, downloaded"
		}
		fmt.Fprintf(out, "memdoorllm   %s (%s, %s)\nmodel   %s at %s\n", p.MemdoorllmCommit, p.MemdoorllmRef, how, p.Model, p.ModelRev)
	}
	if p.Slots > 0 {
		fmt.Fprintf(out, "serve   memdoorllm started on the box, %d slots, port %d\n", p.Slots, memdoorllmPort)
		if p.Guard > 0 {
			fmt.Fprintf(out, "guard   the box destroys itself after %s with no model call (--guard 0: never)\n", p.Guard)
		}
	}
	if strings.Contains(with, "memdoor") {
		fmt.Fprintf(out, "memdoor %s\n", p.Memdoor)
	}
	fmt.Fprintf(out, "the same versions again: %s\n", p.args(with))
	return s, nil
}

// recipeCmd is `hyperscalr recipe memdoorllm,memdoor [versions]`: the script --with
// would run now.
func recipeCmd(ctx context.Context, args []string, out io.Writer) error {
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return fmt.Errorf("usage: hyperscalr recipe %s [--memdoorllm-ref R] [--model M] [--model-rev R] [--memdoor TAG]", strings.Join(recipes, ","))
	}
	fs := flag.NewFlagSet("recipe", flag.ContinueOnError)
	var want pins
	want.register(fs)
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	s, err := pinnedScript(ctx, args[0], want, io.Discard)
	if err != nil {
		return err
	}
	fmt.Fprint(out, s)
	return nil
}

// deploy is `hyperscalr deploy ID --with memdoorllm,memdoor [versions]`: the setup
// run on an instance that is already up, as the script its next start
// runs too. What is at the asked version is kept, what differs upgraded.
func deploy(ctx context.Context, c *vast.Client, args []string, out io.Writer) error {
	id, err := instanceID(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("deploy", flag.ContinueOnError)
	var want pins
	var with string
	fs.StringVar(&with, "with", "", "what to install or upgrade: "+strings.Join(recipes, ","))
	want.register(fs)
	timeout := fs.Duration("timeout", 0, "how long to wait for the setup (default 1h)")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if with == "" {
		return errors.New("usage: hyperscalr deploy ID --with " + strings.Join(recipes, ","))
	}
	s, err := pinnedScript(ctx, with, want, out)
	if err != nil {
		return err
	}
	in, err := c.Instance(ctx, id)
	if err != nil {
		return err
	}
	host, port, ok := in.SSH()
	if !in.Running() || !ok {
		return fmt.Errorf("instance %d is not running (state %s): hyperscalr start %d first", id, in.ActualStatus, id)
	}
	// The markers go before the script starts, so the wait never reads the
	// last setup's ready file.
	run := "rm -f " + readyFile + " " + failedFile + " && cat > /root/hyperscalr-setup.sh && HYPERSCALR_SETUP=1 setsid -f bash /root/hyperscalr-setup.sh < /dev/null > /dev/null 2>&1"
	cmd := exec.CommandContext(ctx, "ssh", "-p", port, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15", "root@"+host, run)
	cmd.Stdin = strings.NewReader(s)
	if b, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("deploy to %d: %v: %s", id, err, strings.TrimSpace(string(b)))
	}
	fmt.Fprintf(out, "deploying to %d\n", id)
	t := *timeout
	if t == 0 {
		t = defaultSetupTimeout
	}
	return waitSetup(ctx, c, id, t, 0, out)
}
