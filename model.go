package main

// A model's shape for the speed estimate, read from the Hugging Face repo:
// config.json and every safetensors header (a few KB each, by byte range;
// the weights are never downloaded). Kept on disk by commit, so a revision
// is read from the network once.

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

var hfBase = "https://huggingface.co"

// tensor is one safetensors entry: what the estimate needs of it.
type tensor struct {
	Name  string  `json:"name"`
	DType string  `json:"dtype"`
	Shape []int64 `json:"shape"`
	Bytes int64   `json:"bytes"`
}

// modelFiles is what is cached for a repo at a commit.
type modelFiles struct {
	Repo    string          `json:"repo"`
	SHA     string          `json:"sha"`
	Config  json.RawMessage `json:"config"`
	Tensors []tensor        `json:"tensors"`
}

// modelRepo names the repo: "org/name", or a bare name under mlx-community
// as --model takes it.
func modelRepo(name string) string {
	if strings.Contains(name, "/") {
		return name
	}
	return "mlx-community/" + name
}

func modelCacheDir() (string, error) {
	if d := os.Getenv("HYPERSCALR_CACHE"); d != "" {
		return filepath.Join(d, "models"), nil
	}
	d, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(d, "hyperscalr", "models"), nil
}

var fullSHA = regexp.MustCompile(`^[0-9a-f]{40}$`)

// loadModel returns the repo's files at rev: from the cache when that commit
// was read before, else from the Hub, then cached. A full commit sha needs no
// network when cached; a branch is resolved to its commit first.
func loadModel(ctx context.Context, hc *http.Client, name, rev string) (*modelFiles, error) {
	repo := modelRepo(name)
	dir, err := modelCacheDir()
	if err != nil {
		return nil, err
	}
	sha := rev
	if !fullSHA.MatchString(rev) {
		if sha, err = resolveRev(ctx, hc, repo, rev); err != nil {
			return nil, err
		}
	}
	path := filepath.Join(dir, filepath.FromSlash(repo), sha+".json")
	if b, err := os.ReadFile(path); err == nil {
		var m modelFiles
		if json.Unmarshal(b, &m) == nil && m.SHA == sha {
			return &m, nil
		}
	}
	m, err := fetchModel(ctx, hc, repo, sha)
	if err != nil {
		return nil, err
	}
	b, err := json.Marshal(m)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return nil, err
	}
	return m, os.Rename(tmp, path)
}

type hfRevision struct {
	SHA      string `json:"sha"`
	Siblings []struct {
		Name string `json:"rfilename"`
	} `json:"siblings"`
}

func hfRev(ctx context.Context, hc *http.Client, repo, rev string) (*hfRevision, error) {
	var r hfRevision
	if err := hfJSON(ctx, hc, fmt.Sprintf("%s/api/models/%s/revision/%s", hfBase, repo, rev), &r); err != nil {
		return nil, err
	}
	if r.SHA == "" {
		return nil, fmt.Errorf("%s@%s: the Hub gave no commit", repo, rev)
	}
	return &r, nil
}

func resolveRev(ctx context.Context, hc *http.Client, repo, rev string) (string, error) {
	r, err := hfRev(ctx, hc, repo, rev)
	if err != nil {
		return "", err
	}
	return r.SHA, nil
}

func fetchModel(ctx context.Context, hc *http.Client, repo, sha string) (*modelFiles, error) {
	r, err := hfRev(ctx, hc, repo, sha)
	if err != nil {
		return nil, err
	}
	m := &modelFiles{Repo: repo, SHA: r.SHA}
	cfg, err := get(ctx, hc, fileURL(repo, sha, "config.json"), "")
	if err != nil {
		return nil, err
	}
	m.Config = cfg
	var files []string
	for _, s := range r.Siblings {
		if strings.HasSuffix(s.Name, ".safetensors") {
			files = append(files, s.Name)
		}
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("%s@%s has no .safetensors file", repo, sha)
	}
	sort.Strings(files)
	for _, f := range files {
		ts, err := readHeader(ctx, hc, fileURL(repo, sha, f))
		if err != nil {
			return nil, fmt.Errorf("%s: %w", f, err)
		}
		m.Tensors = append(m.Tensors, ts...)
	}
	return m, nil
}

func fileURL(repo, sha, file string) string {
	return fmt.Sprintf("%s/%s/resolve/%s/%s", hfBase, repo, sha, file)
}

// readHeader reads a safetensors file's header only: its first 8 bytes are
// the header's length, then the header, a JSON map of tensors.
func readHeader(ctx context.Context, hc *http.Client, url string) ([]tensor, error) {
	b, err := get(ctx, hc, url, "bytes=0-7")
	if err != nil {
		return nil, err
	}
	if len(b) < 8 {
		return nil, errors.New("short header length")
	}
	n := binary.LittleEndian.Uint64(b[:8])
	if n == 0 || n > 100<<20 {
		return nil, fmt.Errorf("header of %d bytes", n)
	}
	h, err := get(ctx, hc, url, fmt.Sprintf("bytes=8-%d", 7+n))
	if err != nil {
		return nil, err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(h, &raw); err != nil {
		return nil, err
	}
	var out []tensor
	for name, v := range raw {
		if name == "__metadata__" {
			continue
		}
		var e struct {
			DType   string  `json:"dtype"`
			Shape   []int64 `json:"shape"`
			Offsets []int64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(v, &e); err != nil || len(e.Offsets) != 2 {
			return nil, fmt.Errorf("tensor %s: bad entry", name)
		}
		out = append(out, tensor{Name: name, DType: e.DType, Shape: e.Shape, Bytes: e.Offsets[1] - e.Offsets[0]})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

func get(ctx context.Context, hc *http.Client, url, rng string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	if rng != "" {
		req.Header.Set("Range", rng)
	}
	if t := os.Getenv("HF_TOKEN"); t != "" {
		req.Header.Set("Authorization", "Bearer "+t)
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusPartialContent {
		return nil, fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	return io.ReadAll(io.LimitReader(resp.Body, 110<<20))
}

func hfJSON(ctx context.Context, hc *http.Client, url string, v any) error {
	b, err := get(ctx, hc, url, "")
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}
