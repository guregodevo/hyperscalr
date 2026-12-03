// Package grant is the permit the endpoint gives a client for one call on
// a GPU host: who asks (a key's id, never the key), for which model and
// run, until when, and with what cap on output tokens. The endpoint signs
// it; the host's memdoorllm checks the signature and the fields with the
// endpoint's public key and calls nobody.
//
// A grant is two base64url parts (no padding) joined by a dot:
//
//	base64url(JSON of Grant) "." base64url(Ed25519 signature of the first part's bytes)
//
// The signature is over the first part as sent, so a verifier never
// re-encodes JSON.
package grant

import (
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
)

// Grant is what a host is asked to honour.
type Grant struct {
	Key       string `json:"kid"`                  // the API key's id
	Model     string `json:"model"`                // the model the call names
	Run       string `json:"run"`                  // the client's run (X-Memdoor-Run)
	Host      string `json:"host"`                 // the host it is for: a grant is refused elsewhere
	Expires   int64  `json:"exp"`                  // Unix seconds: the call must start before
	MaxTokens int    `json:"max_tokens,omitempty"` // cap on output tokens, 0 for none
}

var enc = base64.RawURLEncoding

// Sign is g as the string a client carries.
func Sign(priv ed25519.PrivateKey, g Grant) (string, error) {
	b, err := json.Marshal(g)
	if err != nil {
		return "", err
	}
	payload := enc.EncodeToString(b)
	return payload + "." + enc.EncodeToString(ed25519.Sign(priv, []byte(payload))), nil
}

// Errors a verifier tells apart; each is a 401 to the client.
var (
	ErrMalformed = errors.New("grant: not a grant")
	ErrSignature = errors.New("grant: not signed by the endpoint")
	ErrExpired   = errors.New("grant: expired")
	ErrHost      = errors.New("grant: for another host")
	ErrModel     = errors.New("grant: for another model")
)

// Verify is the grant in s when the endpoint signed it, it has not
// expired at now, and it is for this host and model.
func Verify(pub ed25519.PublicKey, s string, now time.Time, host, model string) (Grant, error) {
	var g Grant
	payload, sig, ok := strings.Cut(s, ".")
	if !ok {
		return g, ErrMalformed
	}
	sb, err := enc.DecodeString(sig)
	if err != nil {
		return g, ErrMalformed
	}
	if !ed25519.Verify(pub, []byte(payload), sb) {
		return g, ErrSignature
	}
	b, err := enc.DecodeString(payload)
	if err != nil {
		return g, ErrMalformed
	}
	if err := json.Unmarshal(b, &g); err != nil {
		return g, fmt.Errorf("%w: %v", ErrMalformed, err)
	}
	switch {
	case now.Unix() >= g.Expires:
		return g, ErrExpired
	case g.Host != host:
		return g, ErrHost
	case g.Model != model:
		return g, ErrModel
	}
	return g, nil
}
