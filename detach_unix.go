//go:build !windows

package main

import (
	"os/exec"
	"syscall"
)

// detach gives cmd a session of its own: it outlives this command and the
// terminal it was started from.
func detach(cmd *exec.Cmd) { cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true} }
