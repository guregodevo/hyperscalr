package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"strconv"

	"github.com/guregodevo/hyperscalr/pool"
)

func ringPath() (string, error) {
	dir, err := poolDir()
	return filepath.Join(dir, "ring.json"), err
}

// keepRing reads ring.json into srv and has srv write it at each change. A
// box whose id is a vast.ai instance that no longer exists is dropped, and
// its runs are placed again at their next call. When vast.ai does not
// answer, every box is kept: a pool that restarts offline loses nothing.
func keepRing(ctx context.Context, srv *pool.Server, alive func(context.Context) (map[int64]bool, error), out io.Writer) error {
	p, err := ringPath()
	if err != nil {
		return err
	}
	b, err := os.ReadFile(p)
	switch {
	case errors.Is(err, fs.ErrNotExist):
	case err != nil:
		return err
	default:
		var snap pool.Snapshot
		if err := json.Unmarshal(b, &snap); err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		if ids, err := alive(ctx); err != nil {
			fmt.Fprintf(out, "vast.ai did not answer (%v): every box of %s is kept\n", err, p)
		} else {
			kept := snap.Members[:0]
			for _, m := range snap.Members {
				if id, err := strconv.ParseInt(m.ID, 10, 64); err == nil && !ids[id] {
					fmt.Fprintf(out, "instance %s is gone: dropped from the pool\n", m.ID)
					continue
				}
				kept = append(kept, m)
			}
			snap.Members = kept
		}
		if err := srv.Restore(snap); err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		fmt.Fprintf(out, "read %s: %d boxes, %d runs\n", p, len(snap.Members), len(snap.Runs))
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return err
	}
	srv.Keep(func(s pool.Snapshot) {
		b, _ := json.MarshalIndent(s, "", " ")
		tmp := p + ".tmp"
		if err := os.WriteFile(tmp, append(b, '\n'), 0o600); err == nil {
			err = os.Rename(tmp, p)
		}
		if err != nil {
			log.Printf("pool: the ring was not saved: %v", err)
		}
	})
	return nil
}
