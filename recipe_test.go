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

var pinned = pins{MemdoorllmRef: "main", MemdoorllmCommit: "f72dc37da3879c7860784ac8abf2b6de1c794508", Model: "Qwen3.8-27B-4bit", ModelRev: "b935172e4bb5dcd0543774a34748fb92422e3027", Memdoor: "v1.840.0"}

// --WITH WRITES ONE SETUP SCRIPT FOR WHAT IT NAMES, at pinned versions.
//
// "memdoor,memdoorllm" installs memdoorllm first, with its commit, the model's
// revision and memdoor's release exported before; the script ends by
// writing the manifest and the ready file, and bash reads it.
func TestWithWritesOneScriptAtPinnedVersions(t *testing.T) {
	s, err := setupScript([]string{"memdoor", "memdoorllm"}, pinned)
	if err != nil {
		t.Fatal(err)
	}
	j, m := strings.Index(s, `echo "== memdoorllm`), strings.Index(s, `echo "== memdoor`)
	if j < 0 || m < 0 || j > m {
		t.Errorf("memdoorllm at %d, memdoor at %d: want both, memdoorllm first", j, m)
	}
	for _, want := range []string{
		"export MEMDOORLLM_COMMIT=f72dc37da3879c7860784ac8abf2b6de1c794508\n",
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
	if strings.Contains(s, "memdoorllm pull") {
		t.Error("memdoorllm pull fetches the newest revision, not the pinned one")
	}
	f := filepath.Join(t.TempDir(), "setup.sh")
	if err := os.WriteFile(f, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command("bash", "-n", f).CombinedOutput(); err != nil {
		t.Errorf("bash -n: %v\n%s", err, out)
	}
}

// memdoor alone installs no memdoorllm and no Go, and exports no memdoorllm setting.
func TestMemdoorAloneInstallsOnlyMemdoor(t *testing.T) {
	s, err := setupScript([]string{"memdoor"}, pins{Memdoor: "v1.840.0"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(s, "== memdoorllm") || strings.Contains(s, "== go") || strings.Contains(s, "MEMDOORLLM_COMMIT") {
		t.Error("memdoor alone builds memdoorllm")
	}
}

// An unknown recipe or a setting that is not one word is refused.
func TestAnUnknownRecipeOrABadSettingIsRefused(t *testing.T) {
	if _, err := setupScript([]string{"vllm"}, pinned); err == nil || !strings.Contains(err.Error(), "memdoorllm, memdoor") {
		t.Errorf("unknown recipe: %v", err)
	}
	for _, v := range []string{"main; rm -rf /", "a b", "$(id)", "x'y", ""} {
		p := pinned
		p.MemdoorllmCommit = v
		if _, err := setupScript([]string{"memdoorllm"}, p); err == nil {
			t.Errorf("MEMDOORLLM_COMMIT %q accepted", v)
		}
	}
}

// THE MOVING NAMES ARE RESOLVED TO EXACT VERSIONS when the box is asked for:
// memdoorllm's branch to its commit, the model's main to its revision, memdoor's
// latest to its tag; and the flags that ask for them again say so.
func TestMovingNamesAreResolvedToExactVersions(t *testing.T) {
	asked := map[string]bool{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked[r.URL.Path] = true
		switch r.URL.Path {
		case "/repos/guregodevo/memdoorllm/commits/main":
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

	p, err := resolvePins(context.Background(), []string{"memdoorllm", "memdoor"}, pins{})
	if err != nil {
		t.Fatal(err)
	}
	if p != pinned {
		t.Errorf("pins %+v, want %+v", p, pinned)
	}
	want := "--with memdoorllm,memdoor --memdoorllm-ref f72dc37da3879c7860784ac8abf2b6de1c794508 --model Qwen3.8-27B-4bit --model-rev b935172e4bb5dcd0543774a34748fb92422e3027 --memdoor v1.840.0"
	if got := p.args("memdoorllm,memdoor"); got != want {
		t.Errorf("args %q\nwant %q", got, want)
	}

	if _, err := resolvePins(context.Background(), []string{"memdoorllm"}, pins{MemdoorllmRef: "no-such-branch"}); err == nil {
		t.Error("an unknown memdoorllm ref resolved")
	}
	clear(asked)
	if _, err := resolvePins(context.Background(), []string{"memdoor"}, pins{}); err != nil || len(asked) != 1 {
		t.Errorf("memdoor alone: %v, asked %v", err, asked)
	}
}

// A MEMDOORLLM RELEASE THAT CARRIES THE CUDA BUILD IS DOWNLOADED, NOT BUILT: the
// script is told the release, and the flags that ask for the same box again
// name the tag. A release without the build, a branch and a commit are built
// as before.
func TestAMemdoorllmReleaseWithTheCUDABuildIsDownloaded(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/guregodevo/memdoorllm/commits/v0.1.25", "/repos/guregodevo/memdoorllm/commits/v0.1.24", "/repos/guregodevo/memdoorllm/commits/main":
			w.Write([]byte(`{"sha":"f72dc37da3879c7860784ac8abf2b6de1c794508"}`))
		case "/repos/guregodevo/memdoorllm/releases/latest":
			w.Write([]byte(`{"tag_name":"v0.1.25"}`))
		case "/repos/guregodevo/memdoorllm/releases/tags/v0.1.25":
			w.Write([]byte(`{"tag_name":"v0.1.25","assets":[{"name":"memdoorllm-linux-amd64"},{"name":"memdoorllm-linux-amd64-cuda.tar.gz"}]}`))
		case "/repos/guregodevo/memdoorllm/releases/tags/v0.1.24":
			w.Write([]byte(`{"tag_name":"v0.1.24","assets":[{"name":"memdoorllm-linux-amd64"}]}`))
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
		p, err := resolvePins(context.Background(), []string{"memdoorllm"}, pins{MemdoorllmRef: ref})
		if err != nil {
			t.Fatal(err)
		}
		if ref == "latest" {
			ref = "v0.1.25" // the release it names now
		}
		if p.MemdoorllmRelease != release {
			t.Errorf("%s: release %q, want %q", ref, p.MemdoorllmRelease, release)
		}
		s, err := setupScript([]string{"memdoorllm"}, p)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Contains(s, "export MEMDOORLLM_RELEASE="+ref+"\n"); got != (release != "") {
			t.Errorf("%s: the script names the release: %v", ref, got)
		}
		again := "--memdoorllm-ref f72dc37da3879c7860784ac8abf2b6de1c794508 "
		if release != "" {
			again = "--memdoorllm-ref " + release + " "
		}
		if !strings.Contains(p.args("memdoorllm"), again) {
			t.Errorf("%s: args %q, want %q in it", ref, p.args("memdoorllm"), again)
		}
	}
}

// --SLOTS HAS THE BOX START MEMDOORLLM: the script exports the slot count and the
// port, starts memdoorllm with them, and is ready only after /health answers.
// Without --slots the script exports neither, so the serve step does not run:
// memdoorllm is installed and not started, as before.
func TestSlotsHasTheBoxStartMemdoorllm(t *testing.T) {
	p := pinned
	p.Slots, p.Guard = 4, defaultGuard
	s, err := setupScript([]string{"memdoorllm"}, p)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"export MEMDOORLLM_SLOTS=4\n",
		"export MEMDOORLLM_PORT=8093\n",
		"export MEMDOORLLM_GUARD_MIN=30\n",
		`/usr/local/bin/hyperscalr-guard "$MEMDOORLLM_GUARD_MIN"`,
		"MEMDOORLLM_PARALLEL=$MEMDOORLLM_SLOTS",
		"bind=127.0.0.1\n",
		`--host "$bind" --port "$MEMDOORLLM_PORT"`,
		`--port "$MEMDOORLLM_PORT" --model "$MODEL"`,
	} {
		if !strings.Contains(s, want) {
			t.Errorf("no %q in the script", want)
		}
	}
	if serve, ready := strings.Index(s, "== memdoorllm serve"), strings.Index(s, "touch /root/hyperscalr-ready"); serve < 0 || serve > ready {
		t.Errorf("memdoorllm serve at %d, ready at %d: want memdoorllm started before the box is ready", serve, ready)
	}
	f := filepath.Join(t.TempDir(), "setup.sh")
	if err := os.WriteFile(f, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command("bash", "-n", f).CombinedOutput(); err != nil {
		t.Errorf("bash -n: %v\n%s", err, out)
	}

	plain, err := setupScript([]string{"memdoorllm"}, pinned)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(plain, "export MEMDOORLLM_SLOTS") || strings.Contains(plain, "export MEMDOORLLM_PORT") {
		t.Error("without --slots the script exports no slot count: memdoorllm must not be started")
	}
	if !strings.Contains(p.args("memdoorllm"), " --slots 4") || strings.Contains(pinned.args("memdoorllm"), "--slots") {
		t.Errorf("the same versions again: %q with slots, %q without", p.args("memdoorllm"), pinned.args("memdoorllm"))
	}
	if _, err := setupScript([]string{"memdoor"}, pins{Memdoor: "v1.840.0", Slots: 2}); err == nil {
		t.Error("--slots without memdoorllm in --with: want an error")
	}
}

func TestTheGuardIsOnlyOnABoxThatStartsMemdoorllmAndCanBeTurnedOff(t *testing.T) {
	for _, c := range []struct {
		slots int
		guard time.Duration
		want  string
	}{
		{2, defaultGuard, "export MEMDOORLLM_GUARD_MIN=30\n"},
		{2, 90 * time.Second, "export MEMDOORLLM_GUARD_MIN=1\n"},
		{2, 0, "export MEMDOORLLM_GUARD_MIN=0\n"},
		{0, defaultGuard, ""},
	} {
		p := pinned
		p.Slots, p.Guard = c.slots, c.guard
		s, err := setupScript([]string{"memdoorllm"}, p)
		if err != nil {
			t.Fatal(err)
		}
		if c.want == "" && strings.Contains(s, "export MEMDOORLLM_GUARD_MIN") {
			t.Errorf("no --slots: the script sets a guard")
		} else if !strings.Contains(s, c.want) {
			t.Errorf("slots %d guard %s: no %q", c.slots, c.guard, c.want)
		}
	}
	p := pinned
	p.Slots, p.Guard = 2, 10*time.Second
	if _, err := setupScript([]string{"memdoorllm"}, p); err == nil {
		t.Error("--guard 10s was taken: the guard counts minutes")
	}
	if got := (pins{MemdoorllmCommit: "c", Model: "M", ModelRev: "r", Slots: 2, Guard: 0}).args("memdoorllm"); !strings.Contains(got, "--guard 0s") {
		t.Errorf("the same versions again: %q, want --guard 0s", got)
	}
}

// A MODEL FILE LINKED INTO THE CACHE'S BLOBS IS NOT READ AGAIN: the size
// check follows the link, or each start downloads the model beside it.
func TestAModelFileThatIsALinkIsMeasuredByItsTarget(t *testing.T) {
	b, err := recipeFiles.ReadFile("recipes/memdoorllm.sh")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `[ -f "$snap/$f" ] && [ "$(stat -L -c %s "$snap/$f")" = "$n" ] && continue`) {
		t.Error("the size check of a model file already there does not follow links (stat -L)")
	}
}
