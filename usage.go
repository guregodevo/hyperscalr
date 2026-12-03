package main

import (
	"bufio"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"text/tabwriter"
)

// usageReport is what a box's memdoorllm posts for one redirected call
// (memdoorllm serve/usage.go): the figures the reply's own usage carried.
type usageReport struct {
	ID               string  `json:"id"`
	Key              string  `json:"kid"`
	Run              string  `json:"run"`
	Model            string  `json:"model"`
	Host             string  `json:"host"`
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	Finish           string  `json:"finish_reason"`
	Started          int64   `json:"started"`
	Seconds          float64 `json:"seconds"`
}

// usageSignature is the header a report is signed in: "sha256=" and the
// hex HMAC-SHA256 of the body with the box's usage key.
const usageSignature = "X-Memdoorllm-Signature"

// usageSignatureBeforeRename is the header a runtime built before the rename
// signs with; boxes already running it keep sending it.
const usageSignatureBeforeRename = "X-Janis-Signature"

// usageMaster is the endpoint's secret every box's usage key is derived
// from: usage.key beside pool.json, 0600, made at first use. A box holds
// its own key only, so a box cannot sign another box's reports.
func usageMaster() ([]byte, error) {
	dir, err := poolDir()
	if err != nil {
		return nil, err
	}
	p := filepath.Join(dir, "usage.key")
	b, err := os.ReadFile(p)
	if err == nil {
		k, err := hex.DecodeString(strings.TrimSpace(string(b)))
		if err != nil || len(k) != 32 {
			return nil, fmt.Errorf("%s is not a usage key", p)
		}
		return k, nil
	}
	if !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	k := make([]byte, 32)
	if _, err := rand.Read(k); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(p, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if errors.Is(err, fs.ErrExist) {
		return usageMaster()
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	_, err = f.WriteString(hex.EncodeToString(k) + "\n")
	return k, err
}

// hostUsageKey is the key box host signs its reports with
// (MEMDOORLLM_USAGE_KEY on the box).
func hostUsageKey(master []byte, host string) string {
	m := hmac.New(sha256.New, master)
	m.Write([]byte("usage:" + host))
	return hex.EncodeToString(m.Sum(nil))
}

func signUsage(key string, body []byte) string {
	m := hmac.New(sha256.New, []byte(key))
	m.Write(body)
	return "sha256=" + hex.EncodeToString(m.Sum(nil))
}

// keyUsage is one API key's total.
type keyUsage struct {
	Calls, PromptTokens, CompletionTokens int
	Seconds                               float64
}

// ledger is the reports the boxes posted: usage.jsonl beside pool.json,
// one accepted report a line, each counted once.
type ledger struct {
	mu     sync.Mutex
	master []byte
	path   string
	seen   map[string]bool // host/id
	byKey  map[string]*keyUsage
}

func openLedger() (*ledger, error) {
	master, err := usageMaster()
	if err != nil {
		return nil, err
	}
	dir, err := poolDir()
	if err != nil {
		return nil, err
	}
	l := &ledger{master: master, path: filepath.Join(dir, "usage.jsonl"), seen: map[string]bool{}, byKey: map[string]*keyUsage{}}
	f, err := os.Open(l.path)
	if errors.Is(err, fs.ErrNotExist) {
		return l, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var u usageReport
		if json.Unmarshal(sc.Bytes(), &u) == nil && u.ID != "" {
			l.count(u)
		}
	}
	return l, sc.Err()
}

// count adds u once. Called with mu held, or before the ledger is shared.
func (l *ledger) count(u usageReport) bool {
	id := u.Host + "/" + u.ID
	if l.seen[id] {
		return false
	}
	l.seen[id] = true
	k := l.byKey[u.Key]
	if k == nil {
		k = &keyUsage{}
		l.byKey[u.Key] = k
	}
	k.Calls++
	k.PromptTokens += u.PromptTokens
	k.CompletionTokens += u.CompletionTokens
	k.Seconds += u.Seconds
	return true
}

// ServeHTTP is POST /v1/usage: a report signed with its host's usage key
// is written to the ledger, once. A report posted again (the box did not
// hear the first answer) is accepted and not counted again.
func (l *ledger) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 64<<10))
	var u usageReport
	if err != nil || json.Unmarshal(body, &u) != nil || u.ID == "" || u.Host == "" || u.Key == "" || u.PromptTokens < 0 || u.CompletionTokens < 0 {
		http.Error(w, `{"error":"not a usage report"}`, http.StatusBadRequest)
		return
	}
	want := signUsage(hostUsageKey(l.master, u.Host), body)
	got := r.Header.Get(usageSignature)
	if got == "" {
		got = r.Header.Get(usageSignatureBeforeRename)
	}
	if !hmac.Equal([]byte(want), []byte(got)) {
		http.Error(w, `{"error":"the report is not signed by its host"}`, http.StatusUnauthorized)
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if !l.seen[u.Host+"/"+u.ID] {
		line, _ := json.Marshal(u)
		f, err := os.OpenFile(l.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
		if err == nil {
			_, err = f.Write(append(line, '\n'))
			if cerr := f.Close(); err == nil {
				err = cerr
			}
		}
		if err != nil {
			// Not on disk: not accepted, the box posts it again.
			http.Error(w, `{"error":"the report was not kept"}`, http.StatusInternalServerError)
			return
		}
		l.count(u)
	}
	w.Header().Set("Content-Type", "application/json")
	io.WriteString(w, `{"accepted":true}`+"\n")
}

// usageCmd is `hyperscalr usage` (tokens per API key) and `hyperscalr usage
// key HOST` (the key a box signs its reports with).
func usageCmd(args []string, out io.Writer) error {
	if len(args) == 2 && args[0] == "key" {
		master, err := usageMaster()
		if err != nil {
			return err
		}
		fmt.Fprintln(out, hostUsageKey(master, args[1]))
		return nil
	}
	if len(args) != 0 {
		return errors.New("hyperscalr usage | usage key HOST")
	}
	l, err := openLedger()
	if err != nil {
		return err
	}
	names := map[string]string{}
	if keys, err := loadKeys(); err == nil {
		for _, k := range keys {
			names[k.ID] = k.Name
		}
	}
	ids := make([]string, 0, len(l.byKey))
	for id := range l.byKey {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	w := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "KEY\tNAME\tCALLS\tPROMPT TOKENS\tOUTPUT TOKENS\tSECONDS")
	for _, id := range ids {
		k := l.byKey[id]
		fmt.Fprintf(w, "%s\t%s\t%d\t%d\t%d\t%.1f\n", id, names[id], k.Calls, k.PromptTokens, k.CompletionTokens, k.Seconds)
	}
	return w.Flush()
}
