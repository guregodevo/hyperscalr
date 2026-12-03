package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"time"
)

// The services versions are resolved at: a test points them at a local
// server.
var (
	githubAPI = "https://api.github.com"
	hubAPI    = "https://huggingface.co"
)

// pins are the exact versions a setup installs: what makes it repeatable.
// A box given the same pins again changes nothing; other pins upgrade (or
// roll back) what differs.
type pins struct {
	MemdoorllmRef, MemdoorllmCommit string // what was asked, and the commit it named
	MemdoorllmRelease               string // the release MemdoorllmRef names, when it carries a CUDA build: downloaded, not built
	Model, ModelRev                 string // an mlx-community model, its revision
	Memdoor                         string // a memdoor release tag
	// Slots, when above 0, has the box start memdoorllm itself with that many
	// requests decoded together, on memdoorllmPort. 0: memdoorllm is installed and
	// not started, as before.
	Slots int
	// Guard, with Slots, is how long the box lives with no model call
	// before it destroys itself. 0: no guard.
	Guard time.Duration
}

// defaultGuard is the guard of a box that starts memdoorllm, unless --guard says
// otherwise.
const defaultGuard = 30 * time.Minute

// memdoorllmPort is where a box's memdoorllm listens when the setup starts it: the
// port pool add tunnels to.
const memdoorllmPort = 8093

// resolvePins turns the moving names in want ("main", the model's "main",
// "latest") into the versions they name now, for the recipes in with.
func resolvePins(ctx context.Context, with []string, want pins) (pins, error) {
	p := want
	if p.MemdoorllmRef == "" {
		p.MemdoorllmRef = "main"
	}
	if p.Model == "" {
		p.Model = "Qwen3.8-27B-4bit"
	}
	if p.ModelRev == "" {
		p.ModelRev = "main"
	}
	if p.Memdoor == "" {
		p.Memdoor = "latest"
	}
	for _, w := range with {
		switch w {
		case "memdoorllm":
			if p.MemdoorllmRef == "latest" {
				var r struct {
					TagName string `json:"tag_name"`
				}
				if err := getJSON(ctx, githubAPI+"/repos/guregodevo/memdoorllm/releases/latest", &r); err != nil {
					return p, fmt.Errorf("memdoorllm latest: %w", err)
				}
				p.MemdoorllmRef = r.TagName
			}
			var c struct{ SHA string }
			if err := getJSON(ctx, githubAPI+"/repos/guregodevo/memdoorllm/commits/"+url.PathEscape(p.MemdoorllmRef), &c); err != nil {
				return p, fmt.Errorf("memdoorllm %s: %w", p.MemdoorllmRef, err)
			}
			p.MemdoorllmCommit = c.SHA
			p.MemdoorllmRelease = memdoorllmCUDARelease(ctx, p.MemdoorllmRef)
			var m struct{ SHA string }
			if err := getJSON(ctx, hubAPI+"/api/models/mlx-community/"+url.PathEscape(p.Model)+"/revision/"+url.PathEscape(p.ModelRev), &m); err != nil {
				return p, fmt.Errorf("model %s at %s: %w", p.Model, p.ModelRev, err)
			}
			p.ModelRev = m.SHA
		case "memdoor":
			path := "/releases/tags/" + url.PathEscape(p.Memdoor)
			if p.Memdoor == "latest" {
				path = "/releases/latest"
			}
			var r struct {
				TagName string `json:"tag_name"`
			}
			if err := getJSON(ctx, githubAPI+"/repos/guregodevo/memdoor"+path, &r); err != nil {
				return p, fmt.Errorf("memdoor %s: %w", p.Memdoor, err)
			}
			p.Memdoor = r.TagName
		}
	}
	return p, nil
}

// memdoorllmCUDAAsset is the release asset a box downloads instead of building.
const memdoorllmCUDAAsset = "memdoorllm-linux-amd64-cuda.tar.gz"

// memdoorllmCUDARelease is ref when it is a memdoorllm release tag that carries the
// CUDA build, "" otherwise (a branch, a commit, an older release, or
// GitHub not answering): the box then builds memdoorllm as before.
func memdoorllmCUDARelease(ctx context.Context, ref string) string {
	var r struct {
		TagName string `json:"tag_name"`
		Assets  []struct{ Name string }
	}
	if getJSON(ctx, githubAPI+"/repos/guregodevo/memdoorllm/releases/tags/"+url.PathEscape(ref), &r) != nil || r.TagName != ref {
		return ""
	}
	for _, a := range r.Assets {
		if a.Name == memdoorllmCUDAAsset {
			return ref
		}
	}
	return ""
}

func getJSON(ctx context.Context, u string, v any) error {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", u, resp.Status)
	}
	return json.NewDecoder(resp.Body).Decode(v)
}

// args are the flags that ask for these pins again: the same box.
func (p pins) args(with string) string {
	s := "--with " + with
	if p.MemdoorllmCommit != "" {
		memdoorllm := p.MemdoorllmCommit
		if p.MemdoorllmRelease != "" {
			memdoorllm = p.MemdoorllmRelease // the tag: the commit alone would be built
		}
		s += fmt.Sprintf(" --memdoorllm-ref %s --model %s --model-rev %s", memdoorllm, p.Model, p.ModelRev)
	}
	if p.Memdoor != "" && p.Memdoor != "latest" {
		s += " --memdoor " + p.Memdoor
	}
	if p.Slots > 0 {
		s += fmt.Sprintf(" --slots %d", p.Slots)
		if p.Guard != defaultGuard {
			s += " --guard " + p.Guard.String()
		}
	}
	return s
}
