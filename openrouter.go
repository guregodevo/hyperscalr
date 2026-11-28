package main

import (
	"context"
	"fmt"
	"net/http"
	"strconv"
)

var openRouterBase = "https://openrouter.ai/api/v1"

// apiPrice is an API host's list price, $ a million tokens.
type apiPrice struct {
	host, quantization string
	in, out            float64
}

// cheapestOpenRouter is the OpenRouter endpoint of model with the lowest
// output price (the public endpoints list; no key).
func cheapestOpenRouter(ctx context.Context, hc *http.Client, model string) (apiPrice, error) {
	var r struct {
		Data struct {
			Endpoints []struct {
				Provider     string `json:"provider_name"`
				Quantization string `json:"quantization"`
				Pricing      struct {
					Prompt     string `json:"prompt"`
					Completion string `json:"completion"`
				} `json:"pricing"`
			} `json:"endpoints"`
		} `json:"data"`
	}
	if err := hfJSON(ctx, hc, fmt.Sprintf("%s/models/%s/endpoints", openRouterBase, model), &r); err != nil {
		return apiPrice{}, err
	}
	best := apiPrice{out: -1}
	for _, e := range r.Data.Endpoints {
		in, err1 := strconv.ParseFloat(e.Pricing.Prompt, 64)
		out, err2 := strconv.ParseFloat(e.Pricing.Completion, 64)
		if err1 != nil || err2 != nil || out <= 0 {
			continue
		}
		if best.out < 0 || out*1e6 < best.out {
			best = apiPrice{host: e.Provider, quantization: e.Quantization, in: in * 1e6, out: out * 1e6}
		}
	}
	if best.out < 0 {
		return apiPrice{}, fmt.Errorf("OpenRouter lists no priced endpoint for %s", model)
	}
	return best, nil
}
