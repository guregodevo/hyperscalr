package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

var pinned = pins{JanisRef: "main", JanisCommit: "f72dc37da3879c7860784ac8abf2b6de1c794508", Model: "Qwen3.8-27B-4bit", ModelRev: "b935172e4bb5dcd0543774a34748fb92422e3027", Memdoor: "v1.840.0"}

// --WITH WRITES ONE SETUP SCRIPT FOR WHAT IT NAMES, at pinned versions.
//
// "memdoor,janis" installs janis first, with its commit, the model's
// revision and memdoor's release exported before; the script ends by
// writing the manifest and the ready file, and bash reads it.
func TestWithWritesOneScriptAtPinnedVersions(t *testing.T) {
	s, err := setupScript([]string{"memdoor", "janis"}, pinned)
	if err != nil {
		t.Fatal(err)
	}
	j, m := strings.Index(s, `echo "== janis`), strings.Index(s, `echo "== memdoor`)
	if j < 0 || m < 0 || j > m {
		t.Errorf("janis at %d, memdoor at %d: want both, janis first", j, m)
	}
	for _, want := range []string{
		"export JANIS_COMMIT=f72dc37da3879c7860784ac8abf2b6de1c794508\n",
		"export MODEL_REV=b935172e4bb5dcd0543774a34748fb92422e3027\n",
		"export MEMDOOR_RELEASE=v1.840.0\n",
		"MEMDOOR_GITHUB_RELEASE=\"$MEMDOOR_RELEASE\"",
		"resolve/$MODEL_REV/",
		"mv /root/hyperscalr-manifest.new /root/hyperscalr-manifest\ntouch /root/hyperscalr-ready\n",
	} {
		if !strings.Contains(s, want) {
			t.Errorf("no %q in the script", want)
		}
	}
	if strings.Contains(s, "janis pull") {
		t.Error("janis pull fetches the newest revision, not the pinned one")
	}
	f := filepath.Join(t.TempDir(), "setup.sh")
	if err := os.WriteFile(f, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command("bash", "-n", f).CombinedOutput(); err != nil {
		t.Errorf("bash -n: %v\n%s", err, out)
	}
}

// memdoor alone installs no janis and no Go, and exports no janis setting.
func TestMemdoorAloneInstallsOnlyMemdoor(t *testing.T) {
	s, err := setupScript([]string{"memdoor"}, pins{Memdoor: "v1.840.0"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(s, "== janis") || strings.Contains(s, "== go") || strings.Contains(s, "JANIS_COMMIT") {
		t.Error("memdoor alone builds janis")
	}
}

// An unknown recipe or a setting that is not one word is refused.
func TestAnUnknownRecipeOrABadSettingIsRefused(t *testing.T) {
	if _, err := setupScript([]string{"vllm"}, pinned); err == nil || !strings.Contains(err.Error(), "janis, memdoor") {
		t.Errorf("unknown recipe: %v", err)
	}
	for _, v := range []string{"main; rm -rf /", "a b", "$(id)", "x'y", ""} {
		p := pinned
		p.JanisCommit = v
		if _, err := setupScript([]string{"janis"}, p); err == nil {
			t.Errorf("JANIS_COMMIT %q accepted", v)
		}
	}
}

// THE MOVING NAMES ARE RESOLVED TO EXACT VERSIONS when the box is asked for:
// janis's branch to its commit, the model's main to its revision, memdoor's
// latest to its tag; and the flags that ask for them again say so.
func TestMovingNamesAreResolvedToExactVersions(t *testing.T) {
	asked := map[string]bool{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked[r.URL.Path] = true
		switch r.URL.Path {
		case "/repos/guregodevo/janis/commits/main":
			w.Write([]byte(`{"sha":"f72dc37da3879c7860784ac8abf2b6de1c794508"}`))
		case "/api/models/mlx-community/Qwen3.8-27B-4bit/revision/main":
			w.Write([]byte(`{"sha":"b935172e4bb5dcd0543774a34748fb92422e3027"}`))
		case "/repos/guregodevo/memdoor/releases/latest":
			w.Write([]byte(`{"tag_name":"v1.840.0"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	githubAPI, hubAPI = srv.URL, srv.URL
	defer func() { githubAPI, hubAPI = "https://api.github.com", "https://huggingface.co" }()

	p, err := resolvePins(context.Background(), []string{"janis", "memdoor"}, pins{})
	if err != nil {
		t.Fatal(err)
	}
	if p != pinned {
		t.Errorf("pins %+v, want %+v", p, pinned)
	}
	want := "--with janis,memdoor --janis-ref f72dc37da3879c7860784ac8abf2b6de1c794508 --model Qwen3.8-27B-4bit --model-rev b935172e4bb5dcd0543774a34748fb92422e3027 --memdoor v1.840.0"
	if got := p.args("janis,memdoor"); got != want {
		t.Errorf("args %q\nwant %q", got, want)
	}

	if _, err := resolvePins(context.Background(), []string{"janis"}, pins{JanisRef: "no-such-branch"}); err == nil {
		t.Error("an unknown janis ref resolved")
	}
	clear(asked)
	if _, err := resolvePins(context.Background(), []string{"memdoor"}, pins{}); err != nil || len(asked) != 1 {
		t.Errorf("memdoor alone: %v, asked %v", err, asked)
	}
}

// A JANIS RELEASE THAT CARRIES THE CUDA BUILD IS DOWNLOADED, NOT BUILT: the
// script is told the release, and the flags that ask for the same box again
// name the tag. A release without the build, a branch and a commit are built
// as before.
func TestAJanisReleaseWithTheCUDABuildIsDownloaded(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/guregodevo/janis/commits/v0.1.25", "/repos/guregodevo/janis/commits/v0.1.24", "/repos/guregodevo/janis/commits/main":
			w.Write([]byte(`{"sha":"f72dc37da3879c7860784ac8abf2b6de1c794508"}`))
		case "/repos/guregodevo/janis/releases/latest":
			w.Write([]byte(`{"tag_name":"v0.1.25"}`))
		case "/repos/guregodevo/janis/releases/tags/v0.1.25":
			w.Write([]byte(`{"tag_name":"v0.1.25","assets":[{"name":"janis-linux-amd64"},{"name":"janis-linux-amd64-cuda.tar.gz"}]}`))
		case "/repos/guregodevo/janis/releases/tags/v0.1.24":
			w.Write([]byte(`{"tag_name":"v0.1.24","assets":[{"name":"janis-linux-amd64"}]}`))
		case "/api/models/mlx-community/Qwen3.8-27B-4bit/revision/main":
			w.Write([]byte(`{"sha":"b935172e4bb5dcd0543774a34748fb92422e3027"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	githubAPI, hubAPI = srv.URL, srv.URL
	defer func() { githubAPI, hubAPI = "https://api.github.com", "https://huggingface.co" }()

	for ref, release := range map[string]string{"latest": "v0.1.25", "v0.1.25": "v0.1.25", "v0.1.24": "", "main": ""} {
		p, err := resolvePins(context.Background(), []string{"janis"}, pins{JanisRef: ref})
		if err != nil {
			t.Fatal(err)
		}
		if ref == "latest" {
			ref = "v0.1.25" // the release it names now
		}
		if p.JanisRelease != release {
			t.Errorf("%s: release %q, want %q", ref, p.JanisRelease, release)
		}
		s, err := setupScript([]string{"janis"}, p)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Contains(s, "export JANIS_RELEASE="+ref+"\n"); got != (release != "") {
			t.Errorf("%s: the script names the release: %v", ref, got)
		}
		again := "--janis-ref f72dc37da3879c7860784ac8abf2b6de1c794508 "
		if release != "" {
			again = "--janis-ref " + release + " "
		}
		if !strings.Contains(p.args("janis"), again) {
			t.Errorf("%s: args %q, want %q in it", ref, p.args("janis"), again)
		}
	}
}

// --SLOTS HAS THE BOX START JANIS: the script exports the slot count and the
// port, starts janis with them, and is ready only after /health answers.
// Without --slots the script exports neither, so the serve step does not run:
// janis is installed and not started, as before.
func TestSlotsHasTheBoxStartJanis(t *testing.T) {
	p := pinned
	p.Slots, p.Guard = 4, defaultGuard
	s, err := setupScript([]string{"janis"}, p)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"export JANIS_SLOTS=4\n",
		"export JANIS_PORT=8093\n",
		"export JANIS_GUARD_MIN=30\n",
		`/usr/local/bin/hyperscalr-guard "$JANIS_GUARD_MIN"`,
		"JANIS_PARALLEL=$JANIS_SLOTS",
		"bind=127.0.0.1\n",
		`--host "$bind" --port "$JANIS_PORT"`,
		`--port "$JANIS_PORT" --model "$MODEL"`,
	} {
		if !strings.Contains(s, want) {
			t.Errorf("no %q in the script", want)
		}
	}
	if serve, ready := strings.Index(s, "== janis serve"), strings.Index(s, "touch /root/hyperscalr-ready"); serve < 0 || serve > ready {
		t.Errorf("janis serve at %d, ready at %d: want janis started before the box is ready", serve, ready)
	}
	f := filepath.Join(t.TempDir(), "setup.sh")
	if err := os.WriteFile(f, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command("bash", "-n", f).CombinedOutput(); err != nil {
		t.Errorf("bash -n: %v\n%s", err, out)
	}

	plain, err := setupScript([]string{"janis"}, pinned)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(plain, "export JANIS_SLOTS") || strings.Contains(plain, "export JANIS_PORT") {
		t.Error("without --slots the script exports no slot count: janis must not be started")
	}
	if !strings.Contains(p.args("janis"), " --slots 4") || strings.Contains(pinned.args("janis"), "--slots") {
		t.Errorf("the same versions again: %q with slots, %q without", p.args("janis"), pinned.args("janis"))
	}
	if _, err := setupScript([]string{"memdoor"}, pins{Memdoor: "v1.840.0", Slots: 2}); err == nil {
		t.Error("--slots without janis in --with: want an error")
	}
}

func TestTheGuardIsOnlyOnABoxThatStartsJanisAndCanBeTurnedOff(t *testing.T) {
	for _, c := range []struct {
		slots int
		guard time.Duration
		want  string
	}{
		{2, defaultGuard, "export JANIS_GUARD_MIN=30\n"},
		{2, 90 * time.Second, "export JANIS_GUARD_MIN=1\n"},
		{2, 0, "export JANIS_GUARD_MIN=0\n"},
		{0, defaultGuard, ""},
	} {
		p := pinned
		p.Slots, p.Guard = c.slots, c.guard
		s, err := setupScript([]string{"janis"}, p)
		if err != nil {
			t.Fatal(err)
		}
		if c.want == "" && strings.Contains(s, "export JANIS_GUARD_MIN") {
			t.Errorf("no --slots: the script sets a guard")
		} else if !strings.Contains(s, c.want) {
			t.Errorf("slots %d guard %s: no %q", c.slots, c.guard, c.want)
		}
	}
	p := pinned
	p.Slots, p.Guard = 2, 10*time.Second
	if _, err := setupScript([]string{"janis"}, p); err == nil {
		t.Error("--guard 10s was taken: the guard counts minutes")
	}
	if got := (pins{JanisCommit: "c", Model: "M", ModelRev: "r", Slots: 2, Guard: 0}).args("janis"); !strings.Contains(got, "--guard 0s") {
		t.Errorf("the same versions again: %q, want --guard 0s", got)
	}
}
