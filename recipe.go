package main

import (
	"embed"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"time"
)

//go:embed recipes/*.sh
var recipeFiles embed.FS

// recipes are what `hyperscalr up --with` installs, in the order they run.
var recipes = []string{"memdoorllm", "memdoor"}

// recipeImage and recipeDisk are up's defaults with --with: CUDA for
// memdoorllm's kernels, room for a 27B at 4 bits and its build.
const (
	recipeImage  = "nvidia/cuda:12.9.1-devel-ubuntu22.04"
	recipeDiskGB = 60
)

// recipeValue is what a pinned setting may hold: a ref, a commit, a model
// name or a tag.
var recipeValue = regexp.MustCompile(`^[A-Za-z0-9._/-]+$`)

// setupScript is the script that installs with, in recipes' order, at the
// versions p pins (resolvePins).
func setupScript(with []string, p pins) (string, error) {
	for _, w := range with {
		if !slices.Contains(recipes, w) {
			return "", fmt.Errorf("no recipe %q: hyperscalr installs %s", w, strings.Join(recipes, ", "))
		}
	}
	if p.Slots < 0 {
		return "", fmt.Errorf("--slots %d: 0 or more", p.Slots)
	}
	if p.Guard < 0 || (p.Guard > 0 && p.Guard < time.Minute) {
		return "", fmt.Errorf("--guard %s: 0 or at least 1m", p.Guard)
	}
	if p.Slots > 0 && !slices.Contains(with, "memdoorllm") {
		return "", fmt.Errorf("--slots starts memdoorllm: it needs memdoorllm in --with")
	}
	vars := [][2]string{}
	if slices.Contains(with, "memdoorllm") {
		vars = append(vars, [2]string{"MEMDOORLLM_REF", p.MemdoorllmRef}, [2]string{"MEMDOORLLM_COMMIT", p.MemdoorllmCommit}, [2]string{"MODEL", p.Model}, [2]string{"MODEL_REV", p.ModelRev})
		if p.MemdoorllmRelease != "" {
			vars = append(vars, [2]string{"MEMDOORLLM_RELEASE", p.MemdoorllmRelease})
		}
		if p.Slots > 0 {
			vars = append(vars, [2]string{"MEMDOORLLM_SLOTS", fmt.Sprint(p.Slots)}, [2]string{"MEMDOORLLM_PORT", fmt.Sprint(memdoorllmPort)},
				[2]string{"MEMDOORLLM_GUARD_MIN", fmt.Sprint(int(p.Guard.Minutes()))})
		}
	}
	if slices.Contains(with, "memdoor") {
		vars = append(vars, [2]string{"MEMDOOR_RELEASE", p.Memdoor})
	}
	var b strings.Builder
	b.WriteString(part("head"))
	for _, v := range vars {
		if !recipeValue.MatchString(v[1]) {
			return "", fmt.Errorf("%s %q: letters, digits and . _ / - only", v[0], v[1])
		}
		fmt.Fprintf(&b, "export %s=%s\n", v[0], v[1])
	}
	for _, r := range recipes {
		if slices.Contains(with, r) {
			b.WriteString("\n" + part(r))
		}
	}
	b.WriteString("\n" + part("tail"))
	return b.String(), nil
}

func part(name string) string {
	b, err := recipeFiles.ReadFile("recipes/" + name + ".sh")
	if err != nil {
		panic(err) // embedded: a missing part is a build mistake
	}
	return string(b)
}
