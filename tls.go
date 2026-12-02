package main

import (
	"crypto/tls"
	"os"
	"sync"
	"time"
)

// certFiles is a certificate read from two files, and read again when the
// certificate file changes: a renewal (certbot, acme.sh) needs no restart.
// A renewed pair that does not load keeps the one in use.
type certFiles struct {
	cert, key string
	mu        sync.Mutex
	mod       time.Time
	loaded    *tls.Certificate
}

func (c *certFiles) get(*tls.ClientHelloInfo) (*tls.Certificate, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	st, err := os.Stat(c.cert)
	if err != nil {
		if c.loaded != nil {
			return c.loaded, nil
		}
		return nil, err
	}
	if c.loaded != nil && st.ModTime().Equal(c.mod) {
		return c.loaded, nil
	}
	pair, err := tls.LoadX509KeyPair(c.cert, c.key)
	if err != nil {
		if c.loaded != nil {
			return c.loaded, nil
		}
		return nil, err
	}
	c.loaded, c.mod = &pair, st.ModTime()
	return c.loaded, nil
}
