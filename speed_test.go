package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/guregodevo/hyperscalr/vast"
)

func near(t *testing.T, what string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-9*math.Max(1, math.Abs(want)) {
		t.Fatalf("%s = %v, want %v", what, got, want)
	}
}

func files(cfg string, ts ...tensor) *modelFiles {
	return &modelFiles{Repo: "o/m", SHA: strings.Repeat("a", 40), Config: json.RawMessage(cfg), Tensors: ts}
}

// A dense model: a step reads every weight once for all streams, and each
// stream's keys and values.
func TestDenseStepReadsWeightsOnceAndEachCache(t *testing.T) {
	m := files(`{"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8}`,
		tensor{Name: "model.layers.0.self_attn.q_proj.weight", DType: "BF16", Shape: []int64{32, 32}, Bytes: 2048},
		tensor{Name: "model.layers.1.self_attn.q_proj.weight", DType: "BF16", Shape: []int64{32, 32}, Bytes: 2048},
		tensor{Name: "lm_head.weight", DType: "BF16", Shape: []int64{100, 32}, Bytes: 6400},
		tensor{Name: "model.embed_tokens.weight", DType: "BF16", Shape: []int64{100, 32}, Bytes: 6400})
	p, err := buildProfile(m, 2)
	if err != nil {
		t.Fatal(err)
	}
	kv := float64(2 * (2 * 2 * 8 * 2) * 1000) // 2 layers · K and V · 2 heads · 8 dims · 2 bytes · 1000 tokens
	near(t, "1 stream", p.stepBytes(1, 1000), 2048*2+6400+kv)
	near(t, "8 streams", p.stepBytes(8, 1000), 2048*2+6400+8*kv)
	near(t, "active params", p.activeParams, 2*32*32+100*32)
	if p.resident != 2048*2+6400*2 {
		t.Fatalf("resident %d", p.resident)
	}
}

// Experts: B tokens choosing k of E touch E·(1−(1−k/E)^B) of them; a looped
// layer is read once a pass; a sliding layer keeps its window; MLX packs
// 32/bits weights a uint32.
func TestExpertsLoopsWindowsAndPackedWeights(t *testing.T) {
	cfg := `{"text_config":{"num_hidden_layers":3,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
	  "n_routed_experts":8,"num_experts_per_tok":2,"local_layer_ids":[0,2],"sliding_window_size":10,
	  "loop_config":{"core_start":1,"core_end":2,"num_passes":3}},"quantization":{"bits":4}}`
	var ts []tensor
	for i := 0; i < 3; i++ {
		ts = append(ts,
			tensor{Name: fmt.Sprintf("model.language_model.layers.%d.mlp.experts.gate_up_proj.weight", i), DType: "U32", Shape: []int64{8, 4, 1}, Bytes: 128},
			tensor{Name: fmt.Sprintf("model.language_model.layers.%d.mlp.experts.gate_up_proj.scales", i), DType: "U8", Shape: []int64{8, 4, 1}, Bytes: 32},
			tensor{Name: fmt.Sprintf("model.language_model.layers.%d.self_attn.q_proj.weight", i), DType: "U32", Shape: []int64{8, 1}, Bytes: 32})
	}
	ts = append(ts, tensor{Name: "model.language_model.layers.3.mlp.experts.gate_up_proj.weight", DType: "U32", Shape: []int64{8, 4, 1}, Bytes: 999},
		tensor{Name: "model.vision_tower.layers.0.attn.weight", DType: "BF16", Shape: []int64{10}, Bytes: 20},
		tensor{Name: "lm_head.weight", DType: "U32", Shape: []int64{10, 1}, Bytes: 40})
	p, err := buildProfile(files(cfg, ts...), 2)
	if err != nil {
		t.Fatal(err)
	}
	if p.layers[1].passes != 3 || p.layers[0].passes != 1 || p.layers[0].kind != slidingAttn || p.layers[1].kind != fullAttn {
		t.Fatalf("layers %+v", p.layers)
	}
	u := func(b int) float64 { return 1 - math.Pow(1-2.0/8, float64(b)) }
	passes := 1.0 + 3 + 1
	kvTok := float64(2 * 1 * 4 * 2)
	cache := func(ctx float64) float64 { return 2*kvTok*math.Min(ctx, 10) + 3*kvTok*ctx }
	for _, b := range []int{1, 4, 16} {
		near(t, fmt.Sprintf("bytes at %d", b), p.stepBytes(b, 100), passes*(32+160*u(b))+40+float64(b)*cache(100))
	}
	// 8 experts of 4·8 weights a layer (a uint32 holds 8 four-bit weights), 2 a token; q 8·8; head 10·8.
	near(t, "active params", p.activeParams, passes*(64+256*2.0/8)+80)
	near(t, "cache size", float64(p.cacheSize(100)), cache(100))
}

// Linear-attention layers hold a fixed state: read and written each step.
func TestLinearAttentionState(t *testing.T) {
	cfg := `{"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
	  "layer_types":["linear_attention","full_attention"],"linear_num_value_heads":2,"linear_key_head_dim":4,
	  "linear_value_head_dim":4,"linear_num_key_heads":1,"linear_conv_kernel_dim":4,"mamba_ssm_dtype":"float32"}`
	p, err := buildProfile(files(cfg), 2)
	if err != nil {
		t.Fatal(err)
	}
	state := int64(2*4*4*4 + (2*1*4+2*4)*3*2)
	if p.layers[0].state != state || p.layers[1].kind != fullAttn {
		t.Fatalf("layers %+v", p.layers)
	}
	if got, want := p.cacheRead(50), 2*state+2*1*4*2*50; got != int64(want) {
		t.Fatalf("cache read %d, want %d", got, want)
	}
}

// Streams are bounded by memory, and by a target speed a stream.
func TestStreamsFitMemoryAndKeepTheTarget(t *testing.T) {
	p := &profile{layers: []layer{{passes: 1, dense: 1e9, kvToken: 1000, attnWidth: 1}}, resident: 1e9}
	c := card{bandwidth: 1e11, memory: 1e9 + 2e9 + 10*1e6, dph: 1}
	e := p.at(c, 1000, 2e9, 0)
	if e.maxStreams != 10 || e.streams != 10 {
		t.Fatalf("%+v", e)
	}
	near(t, "box", e.box, 10*1e11/(1e9+10*1e6))
	// 1 stream: 1e11/(1e9+1e6) ≈ 99.9 tok/s; each stream adds 1e6 bytes a step.
	f := p.at(c, 1000, 2e9, 99.5)
	if f.streams != 5 || f.stream < 99.5 {
		t.Fatalf("%+v", f)
	}
	if g := p.at(c, 1000, 2e9, 200); g.streams != 0 {
		t.Fatalf("%+v", g)
	}
	near(t, "$/M", perMillion(3.6, 1000), 1) // 1,000 tok/s is 3.6M tokens an hour
}

// A revision's headers are read from the Hub once, then from the cache.
func TestModelReadOnceThenCached(t *testing.T) {
	t.Setenv("HYPERSCALR_CACHE", t.TempDir())
	sha := strings.Repeat("b", 40)
	header := []byte(`{"__metadata__":{},"model.layers.0.mlp.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}`)
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/models/o/m/revision/"):
			fmt.Fprintf(w, `{"sha":%q,"siblings":[{"rfilename":"config.json"},{"rfilename":"model.safetensors"}]}`, sha)
		case strings.HasSuffix(r.URL.Path, "/config.json"):
			fmt.Fprint(w, `{"num_hidden_layers":1}`)
		case strings.HasSuffix(r.URL.Path, "/model.safetensors"):
			body := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
			body = append(body, header...)
			var a, b int
			fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &a, &b)
			w.WriteHeader(http.StatusPartialContent)
			w.Write(body[a : b+1])
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	hfBase = srv.URL
	defer func() { hfBase = "https://huggingface.co" }()
	m, err := loadModel(context.Background(), srv.Client(), "o/m", "main")
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Tensors) != 1 || m.Tensors[0].Bytes != 12 || m.SHA != sha {
		t.Fatalf("%+v", m)
	}
	first := hits.Load()
	if _, err := loadModel(context.Background(), srv.Client(), "o/m", sha); err != nil {
		t.Fatal(err)
	}
	if hits.Load() != first {
		t.Fatalf("a cached commit went to the network: %d requests, then %d", first, hits.Load())
	}
}

func TestCheapestOpenRouterHost(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"data":{"endpoints":[
		  {"provider_name":"A","quantization":"fp8","pricing":{"prompt":"0.0000001","completion":"0.0000004"}},
		  {"provider_name":"B","quantization":"nvfp4","pricing":{"prompt":"0.00000002625","completion":"0.000000105"}}]}}`)
	}))
	defer srv.Close()
	openRouterBase = srv.URL
	defer func() { openRouterBase = "https://openrouter.ai/api/v1" }()
	p, err := cheapestOpenRouter(context.Background(), srv.Client(), "x/y")
	if err != nil {
		t.Fatal(err)
	}
	if p.host != "B" {
		t.Fatalf("%+v", p)
	}
	near(t, "out", p.out, 0.105)
	near(t, "in", p.in, 0.02625)
}

// Several GPUs: split by tensor, bandwidth and memory add up; by layers,
// memory adds up and a step reads at one GPU's bandwidth.
func TestSplitByTensorOrByLayers(t *testing.T) {
	o := vast.Offer{NumGPUs: 2, GPUMemBW: 1000, GPURAMMB: 1024, TotalFlops: 100, DPHTotal: 1}
	ten, lay := offerCard(o, splitTensor), offerCard(o, splitLayers)
	near(t, "tensor bandwidth", ten.bandwidth, 2e12)
	near(t, "layers bandwidth", lay.bandwidth, 1e12)
	near(t, "memory either way", lay.memory, ten.memory)
	near(t, "layers flops", lay.flops, 50e12)
}
