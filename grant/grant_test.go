package grant

import (
	"crypto/ed25519"
	"errors"
	"strings"
	"testing"
	"time"
)

func TestAGrantIsHonouredOnlyAsSigned(t *testing.T) {
	pub, priv, _ := ed25519.GenerateKey(nil)
	_, other, _ := ed25519.GenerateKey(nil)
	now := time.Unix(1_800_000_000, 0)
	g := Grant{Key: "key_1", Model: "M", Run: "r", Host: "h1", Expires: now.Add(time.Minute).Unix(), MaxTokens: 4096}
	s, err := Sign(priv, g)
	if err != nil {
		t.Fatal(err)
	}
	if strings.ContainsAny(s, "+/= ") {
		t.Fatalf("%q does not go in a URL as it is", s)
	}
	if got, err := Verify(pub, s, now, "h1", "M"); err != nil || got != g {
		t.Fatalf("a valid grant: %+v %v", got, err)
	}
	forged, _ := Sign(other, g)
	payload, sig, _ := strings.Cut(s, ".")
	longer := g
	longer.Expires += 3600
	edited, _ := Sign(other, longer)
	editedPayload, _, _ := strings.Cut(edited, ".")
	for _, c := range []struct {
		name, s     string
		at          time.Time
		host, model string
		want        error
	}{
		{"signed by another key", forged, now, "h1", "M", ErrSignature},
		{"its payload changed, the signature kept", editedPayload + "." + sig, now, "h1", "M", ErrSignature},
		{"expired", s, now.Add(time.Minute), "h1", "M", ErrExpired},
		{"on another host", s, now, "h2", "M", ErrHost},
		{"for another model", s, now, "h1", "N", ErrModel},
		{"no signature", payload, now, "h1", "M", ErrMalformed},
		{"empty", "", now, "h1", "M", ErrMalformed},
	} {
		if _, err := Verify(pub, c.s, c.at, c.host, c.model); !errors.Is(err, c.want) {
			t.Errorf("%s: %v, want %v", c.name, err, c.want)
		}
	}
}
