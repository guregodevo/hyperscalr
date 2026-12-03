package main

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/guregodevo/hyperscalr/grant"
	"github.com/guregodevo/hyperscalr/pool"
)

func enc(b []byte) string { return base64.RawURLEncoding.EncodeToString(b) }

// grantKey is the endpoint's signing key: grant.key beside pool.json, 0600,
// made the first time it is asked for. Its public half is what each host's
// memdoorllm is started with.
func grantKey() (ed25519.PrivateKey, error) {
	dir, err := poolDir()
	if err != nil {
		return nil, err
	}
	p := filepath.Join(dir, "grant.key")
	b, err := os.ReadFile(p)
	if err == nil {
		seed, err := base64.RawURLEncoding.DecodeString(strings.TrimSpace(string(b)))
		if err != nil || len(seed) != ed25519.SeedSize {
			return nil, fmt.Errorf("%s is not a grant key", p)
		}
		return ed25519.NewKeyFromSeed(seed), nil
	}
	if !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	seed := make([]byte, ed25519.SeedSize)
	if _, err := rand.Read(seed); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	// O_EXCL: two commands started together do not each write a key.
	f, err := os.OpenFile(p, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if errors.Is(err, fs.ErrExist) {
		return grantKey()
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if _, err := f.WriteString(enc(seed) + "\n"); err != nil {
		return nil, err
	}
	return ed25519.NewKeyFromSeed(seed), nil
}

// grantURL is where a placed call is sent on to: the box's public address,
// the chat path, and a grant for this key, run, model and box.
func grantURL(priv ed25519.PrivateKey, c pool.Call, expires time.Time, maxTokens int) (string, error) {
	g, err := grant.Sign(priv, grant.Grant{Key: c.Key, Model: c.Model, Run: c.Run, Host: c.Box.GrantHost(), Expires: expires.Unix(), MaxTokens: maxTokens})
	if err != nil {
		return "", err
	}
	u, err := url.Parse(c.Box.Public)
	if err != nil {
		return "", fmt.Errorf("box %s: %w", c.Box.ID, err)
	}
	u.Path = strings.TrimRight(u.Path, "/") + "/v1/chat/completions"
	u.RawQuery = "grant=" + g
	return u.String(), nil
}

// grantCmd is `hyperscalr grant pubkey | verify GRANT HOST MODEL`, on the
// host that serves the pool.
func grantCmd(args []string, out io.Writer) error {
	const usage = "hyperscalr grant pubkey | verify GRANT HOST MODEL"
	if len(args) == 0 {
		return errors.New(usage)
	}
	priv, err := grantKey()
	if err != nil {
		return err
	}
	pub := priv.Public().(ed25519.PublicKey)
	switch {
	case args[0] == "pubkey" && len(args) == 1:
		fmt.Fprintln(out, enc(pub))
		return nil
	case args[0] == "verify" && len(args) == 4:
		g, err := grant.Verify(pub, args[1], time.Now(), args[2], args[3])
		if err != nil {
			return err
		}
		fmt.Fprintf(out, "valid: key %s, run %s, model %s, host %s, max tokens %d, %s left\n", g.Key, g.Run, g.Model, g.Host, g.MaxTokens,
			time.Until(time.Unix(g.Expires, 0)).Round(time.Second))
		return nil
	}
	return errors.New(usage)
}
