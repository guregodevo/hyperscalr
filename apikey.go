package main

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sync"
	"text/tabwriter"
	"time"
)

// apiKey is one key `pool serve --auth` accepts. The key itself is shown
// once, by `apikey add`; the file keeps its SHA-256.
type apiKey struct {
	ID      string     `json:"id"`
	Name    string     `json:"name"`
	Hash    string     `json:"sha256"`
	Created time.Time  `json:"created"`
	Revoked *time.Time `json:"revoked,omitempty"`
}

// apiKeyPrefix starts every key, so one found in a log or a commit is
// recognised.
const apiKeyPrefix = "hs_"

func keysPath() (string, error) {
	dir, err := poolDir()
	return filepath.Join(dir, "apikeys.json"), err
}

func hashKey(key string) string {
	sum := sha256.Sum256([]byte(key))
	return hex.EncodeToString(sum[:])
}

func loadKeys() ([]apiKey, error) {
	p, err := keysPath()
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile(p)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var keys []apiKey
	if err := json.Unmarshal(b, &keys); err != nil {
		return nil, fmt.Errorf("%s: %w", p, err)
	}
	return keys, nil
}

func saveKeys(keys []apiKey) error {
	p, err := keysPath()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return err
	}
	b, _ := json.MarshalIndent(keys, "", " ")
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// apikeyCmd is `hyperscalr apikey add NAME | ls | revoke ID`, run on the
// host that serves the pool. A served pool reads the change at its next
// request: no restart.
func apikeyCmd(args []string, out io.Writer) error {
	const usage = "hyperscalr apikey add NAME | ls | revoke ID"
	if len(args) == 0 {
		return errors.New(usage)
	}
	keys, err := loadKeys()
	if err != nil {
		return err
	}
	switch {
	case args[0] == "add" && len(args) == 2:
		raw := make([]byte, 24)
		if _, err := rand.Read(raw); err != nil {
			return err
		}
		key := apiKeyPrefix + hex.EncodeToString(raw)
		hash := hashKey(key)
		k := apiKey{ID: "key_" + hash[:10], Name: args[1], Hash: hash, Created: time.Now().UTC().Truncate(time.Second)}
		if err := saveKeys(append(keys, k)); err != nil {
			return err
		}
		fmt.Fprintf(out, "%s\n%s (%s): shown once, only its hash is kept\n", key, k.ID, k.Name)
		return nil
	case args[0] == "ls" && len(args) == 1:
		w := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
		fmt.Fprintln(w, "ID\tNAME\tCREATED\tSTATE")
		for _, k := range keys {
			state := "valid"
			if k.Revoked != nil {
				state = "revoked " + k.Revoked.Format(time.DateOnly)
			}
			fmt.Fprintf(w, "%s\t%s\t%s\t%s\n", k.ID, k.Name, k.Created.Format(time.DateOnly), state)
		}
		return w.Flush()
	case args[0] == "revoke" && len(args) == 2:
		for i := range keys {
			if keys[i].ID != args[1] {
				continue
			}
			if keys[i].Revoked == nil {
				now := time.Now().UTC().Truncate(time.Second)
				keys[i].Revoked = &now
				if err := saveKeys(keys); err != nil {
					return err
				}
			}
			fmt.Fprintf(out, "%s (%s) revoked\n", keys[i].ID, keys[i].Name)
			return nil
		}
		return fmt.Errorf("no key %s (hyperscalr apikey ls)", args[1])
	}
	return errors.New(usage)
}

// keyring is the valid keys of a served pool, read again when the file
// changes.
type keyring struct {
	mu     sync.Mutex
	path   string
	mod    time.Time
	size   int64
	byHash map[string]string // sha256 -> key id, valid keys only
}

func openKeyring() (*keyring, error) {
	p, err := keysPath()
	if err != nil {
		return nil, err
	}
	k := &keyring{path: p}
	return k, k.reload()
}

func (k *keyring) reload() error {
	st, err := os.Stat(k.path)
	if errors.Is(err, fs.ErrNotExist) {
		k.byHash, k.mod, k.size = map[string]string{}, time.Time{}, 0
		return nil
	}
	if err != nil {
		return err
	}
	if k.byHash != nil && st.ModTime().Equal(k.mod) && st.Size() == k.size {
		return nil
	}
	keys, err := loadKeys()
	if err != nil {
		return err
	}
	m := map[string]string{}
	for _, key := range keys {
		if key.Revoked == nil {
			m[key.Hash] = key.ID
		}
	}
	k.byHash, k.mod, k.size = m, st.ModTime(), st.Size()
	return nil
}

// check is the id of a valid key. A file that cannot be read keeps the
// keys read before: a half-written file does not open or close the pool.
func (k *keyring) check(key string) (string, bool) {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.reload()
	id, ok := k.byHash[hashKey(key)]
	return id, ok
}
