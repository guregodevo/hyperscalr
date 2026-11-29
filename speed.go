package main

// hyperscalr speed: how fast a model decodes on each offer, from the model's
// exact bytes and the card's measured bandwidth, memory and FLOPS. No run.
//
// Decode is a sequence of steps; each step makes one token for each of the B
// streams decoding together. A step reads every weight it uses once, for all
// B, and each stream's own cache:
//
//	bytes(B) = Σ_layers passes·(dense + experts·u(B)) + head + B·cache_read(L)
//	u(B)     = 1 − (1 − k/E)^B   the expected share of a layer's E experts
//	                             that B tokens choosing k each touch; uniform
//	                             routing touches the most (Jensen), so this
//	                             is an upper bound on bytes
//	step(B)  = max(bytes(B) / bandwidth, B·flops_per_token(L) / FLOPS)
//
// One stream then makes 1/step(B) tokens a second and the box B/step(B).
// Memory bounds B: weights + reserve + B·cache(L) ≤ the card's memory.
// The figure is a ceiling: an engine reaches some share of it.

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"regexp"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/guregodevo/hyperscalr/vast"
)

type attnKind int

const (
	fullAttn attnKind = iota
	slidingAttn
	linearAttn
)

// layer is one decoder layer as a step uses it.
type layer struct {
	passes       int   // times a token runs it (a looped layer runs more than once)
	dense        int64 // bytes read whatever the batch: attention, norms, router
	experts      int64 // bytes of all its routed experts
	denseParams  int64
	expertParams int64 // params of all its routed experts
	kind         attnKind
	window       int64 // sliding: tokens kept
	kvToken      int64 // full/sliding: cache bytes a token
	state        int64 // linear: the fixed state's bytes, read and written each step
	attnWidth    int64 // heads·head_dim: attention FLOPs grow with it and the context
}

// profile is a model as the estimate sees it.
type profile struct {
	repo, sha    string
	layers       []layer
	head         int64 // the output projection's bytes, read every step
	headParams   int64
	resident     int64 // every weight's bytes, held in memory
	nExperts, k  int
	activeParams float64
}

func (p *profile) expertShare(b int) float64 {
	if p.nExperts == 0 || p.k == 0 {
		return 1
	}
	return 1 - math.Pow(1-float64(p.k)/float64(p.nExperts), float64(b))
}

// stepBytes is what one step of b streams at context ctx reads.
func (p *profile) stepBytes(b int, ctx int64) float64 {
	u := p.expertShare(b)
	w := float64(p.head)
	for _, l := range p.layers {
		w += float64(l.passes) * (float64(l.dense) + float64(l.experts)*u)
	}
	return w + float64(b)*float64(p.cacheRead(ctx))
}

func (l layer) tokens(ctx int64) int64 {
	if l.kind == slidingAttn && l.window > 0 && ctx > l.window {
		return l.window
	}
	return ctx
}

// cacheRead is one stream's cache bytes a step reads at context ctx.
func (p *profile) cacheRead(ctx int64) int64 {
	var n int64
	for _, l := range p.layers {
		switch l.kind {
		case linearAttn:
			n += int64(l.passes) * 2 * l.state
		default:
			n += int64(l.passes) * l.kvToken * l.tokens(ctx)
		}
	}
	return n
}

// cacheSize is the memory one stream holds at context ctx.
func (p *profile) cacheSize(ctx int64) int64 {
	var n int64
	for _, l := range p.layers {
		switch l.kind {
		case linearAttn:
			n += int64(l.passes) * l.state
		default:
			n += int64(l.passes) * l.kvToken * l.tokens(ctx)
		}
	}
	return n
}

// tokenFlops is one token's FLOPs at context ctx: 2 a weight it uses, and
// the attention over its context.
func (p *profile) tokenFlops(ctx int64) float64 {
	f := 2 * p.activeParams
	for _, l := range p.layers {
		switch l.kind {
		case linearAttn:
			f += float64(l.passes) * 4 * float64(l.state) / 4
		default:
			f += float64(l.passes) * 4 * float64(l.attnWidth) * float64(l.tokens(ctx))
		}
	}
	return f
}

// card is what the estimate needs of an offer.
type card struct {
	bandwidth float64 // bytes/s
	memory    float64 // bytes
	flops     float64 // FLOP/s
	dph       float64 // $/h
}

// Ways a machine's GPUs share a model.
const (
	// splitTensor: every GPU holds a share of every layer (its experts, its
	// heads) and works on every step at once. Bandwidth, memory and FLOPS
	// add up; the exchange between GPUs after each layer is not counted.
	splitTensor = "tensor"
	// splitLayers: each GPU holds whole layers and a step passes through
	// them in turn. Memory adds up; a step reads at one GPU's bandwidth.
	splitLayers = "layers"
)

func offerCard(o vast.Offer, split string) card {
	n := float64(max(o.NumGPUs, 1))
	c := card{bandwidth: o.GPUMemBW * 1e9 * n, memory: o.GPURAMMB * (1 << 20) * n,
		flops: o.TotalFlops * 1e12, dph: o.DPHTotal}
	if split == splitLayers {
		c.bandwidth, c.flops = o.GPUMemBW*1e9, c.flops/n
	}
	return c
}

// estimate is one card's figures at a batch.
type estimate struct {
	streams              int
	maxStreams           int
	stream, box, prefill float64 // tok/s
	bound                string  // "memory" when bandwidth sets the step, "compute" when FLOPS do
}

func (p *profile) step(c card, b int, ctx int64) (float64, string) {
	mem := p.stepBytes(b, ctx) / c.bandwidth
	cmp := 0.0
	if c.flops > 0 {
		cmp = float64(b) * p.tokenFlops(ctx) / c.flops
	}
	if cmp > mem {
		return cmp, "compute"
	}
	return mem, "memory"
}

// maxStreams is how many streams at context ctx fit beside the weights.
func (p *profile) maxStreams(c card, ctx int64, reserve float64) int {
	free := c.memory - float64(p.resident) - reserve
	per := float64(p.cacheSize(ctx))
	if free <= 0 || per <= 0 {
		return 0
	}
	return int(free / per)
}

// at estimates the card at the most streams that fit, or, with a target
// speed a stream, at the most streams that still decode each at least that
// fast.
func (p *profile) at(c card, ctx int64, reserve, target float64) estimate {
	e := estimate{maxStreams: p.maxStreams(c, ctx, reserve)}
	if e.maxStreams == 0 {
		return e
	}
	b := e.maxStreams
	if target > 0 {
		lo, hi := 0, e.maxStreams
		for lo < hi {
			m := (lo + hi + 1) / 2
			if t, _ := p.step(c, m, ctx); 1/t >= target {
				lo = m
			} else {
				hi = m - 1
			}
		}
		if lo == 0 {
			return e
		}
		b = lo
	}
	t, bound := p.step(c, b, ctx)
	e.streams, e.stream, e.box, e.bound = b, 1/t, float64(b)/t, bound
	if c.flops > 0 {
		e.prefill = c.flops / p.tokenFlops(ctx/2)
	}
	return e
}

func versus(card, api float64) string {
	r := card / api
	if r < 1 {
		return fmt.Sprintf("%.2f× (cheaper)", r)
	}
	return fmt.Sprintf("%.1f×", r)
}

// fixed is the card at exactly b streams.
func (p *profile) fixed(c card, ctx int64, b, most int) estimate {
	t, bound := p.step(c, b, ctx)
	e := estimate{streams: b, maxStreams: most, stream: 1 / t, box: float64(b) / t, bound: bound}
	if c.flops > 0 {
		e.prefill = c.flops / p.tokenFlops(ctx/2)
	}
	return e
}

func perMillion(dph, tokPerSec float64) float64 {
	if tokPerSec <= 0 {
		return math.Inf(1)
	}
	return dph / (3600 * tokPerSec) * 1e6
}

// --- the profile from the repo's config and tensors --------------------------

var (
	layerIndex = regexp.MustCompile(`(?:^|\.)layers\.(\d+)\.`)
	notText    = regexp.MustCompile(`vision|visual|audio|mtp|multi_modal|image|patch_embed`)
	expertName = regexp.MustCompile(`\.experts\.`)
)

type modelConfig map[string]any

func (c modelConfig) num(keys ...string) float64 {
	for _, k := range keys {
		if v, ok := c[k].(float64); ok {
			return v
		}
	}
	return 0
}

func (c modelConfig) str(k string) string { s, _ := c[k].(string); return s }

func buildProfile(m *modelFiles, kvBytes int64) (*profile, error) {
	var top modelConfig
	if err := json.Unmarshal(m.Config, &top); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	cfg := top
	if tc, ok := top["text_config"].(map[string]any); ok {
		cfg = tc
	}
	n := int(cfg.num("num_hidden_layers", "n_layer", "num_layers"))
	if n == 0 {
		return nil, errors.New("config.json names no num_hidden_layers")
	}
	bits := 16.0
	for _, q := range []string{"quantization", "quantization_config"} {
		if qc, ok := top[q].(map[string]any); ok {
			if b := modelConfig(qc).num("bits"); b > 0 {
				bits = b
				break
			}
		}
	}
	p := &profile{repo: m.Repo, sha: m.SHA, layers: make([]layer, n),
		nExperts: int(cfg.num("n_routed_experts", "num_experts", "num_local_experts")),
		k:        int(cfg.num("num_experts_per_tok", "moe_topk", "num_experts_per_token"))}

	var head, embed int64
	var headP, embedP int64
	for _, t := range m.Tensors {
		p.resident += t.Bytes
		if notText.MatchString(t.Name) {
			continue
		}
		params := paramsOf(t, bits)
		if mm := layerIndex.FindStringSubmatch(t.Name); mm != nil {
			var i int
			fmt.Sscan(mm[1], &i)
			if i >= n {
				continue // past the decoder: a draft head's layers
			}
			l := &p.layers[i]
			if expertName.MatchString(t.Name) {
				l.experts += t.Bytes
				l.expertParams += params
			} else {
				l.dense += t.Bytes
				l.denseParams += params
			}
			continue
		}
		switch {
		case strings.Contains(t.Name, "lm_head"):
			head += t.Bytes
			headP += params
		case strings.Contains(t.Name, "embed_tokens"):
			embed += t.Bytes
			embedP += params
		}
	}
	if head == 0 { // tied: the embedding is the output projection
		head, headP = embed, embedP
	}
	p.head, p.headParams = head, headP

	heads := cfg.num("num_attention_heads")
	kvHeads := cfg.num("num_key_value_heads")
	if kvHeads == 0 {
		kvHeads = heads
	}
	headDim := cfg.num("head_dim")
	if headDim == 0 && heads > 0 {
		headDim = cfg.num("hidden_size") / heads
	}
	swaKV, swaDim, swaHeads := cfg.num("swa_num_key_value_heads"), cfg.num("swa_head_dim"), cfg.num("swa_num_attention_heads")
	if swaKV == 0 {
		swaKV = kvHeads
	}
	if swaDim == 0 {
		swaDim = headDim
	}
	if swaHeads == 0 {
		swaHeads = heads
	}
	window := int64(cfg.num("sliding_window_size", "sliding_window"))
	ssm := int64(2)
	if strings.Contains(cfg.str("mamba_ssm_dtype"), "32") {
		ssm = 4
	}
	linState := int64(cfg.num("linear_num_value_heads")*cfg.num("linear_key_head_dim")*cfg.num("linear_value_head_dim")) * ssm
	convDim := int64(2*cfg.num("linear_num_key_heads")*cfg.num("linear_key_head_dim") + cfg.num("linear_num_value_heads")*cfg.num("linear_value_head_dim"))
	linState += convDim * int64(max(cfg.num("linear_conv_kernel_dim")-1, 0)) * 2

	kinds := layerKinds(cfg, n)
	for i := range p.layers {
		l := &p.layers[i]
		l.passes, l.kind = 1, kinds[i]
		switch l.kind {
		case linearAttn:
			l.state = linState
		case slidingAttn:
			l.window = window
			l.kvToken = 2 * int64(swaKV*swaDim) * kvBytes
			l.attnWidth = int64(swaHeads * swaDim)
		default:
			l.kvToken = 2 * int64(kvHeads*headDim) * kvBytes
			l.attnWidth = int64(heads * headDim)
		}
	}
	if lc, ok := cfg["loop_config"].(map[string]any); ok {
		lcfg := modelConfig(lc)
		s, e, k := int(lcfg.num("core_start")), int(lcfg.num("core_end")), int(lcfg.num("num_passes"))
		for i := s; i < e && i < n && k > 1; i++ {
			p.layers[i].passes = k
		}
	}
	active := float64(p.headParams)
	for _, l := range p.layers {
		a := float64(l.denseParams)
		if p.nExperts > 0 && p.k > 0 {
			a += float64(l.expertParams) * float64(p.k) / float64(p.nExperts)
		} else {
			a += float64(l.expertParams)
		}
		active += float64(l.passes) * a
	}
	p.activeParams = active
	return p, nil
}

// paramsOf counts a tensor's weights: an MLX packed integer weight holds
// 32/bits of them a uint32; scales and biases are not weights.
func paramsOf(t tensor, bits float64) int64 {
	if strings.HasSuffix(t.Name, ".scales") || strings.HasSuffix(t.Name, ".biases") || strings.HasSuffix(t.Name, "global_scale") {
		return 0
	}
	n := int64(1)
	for _, d := range t.Shape {
		n *= d
	}
	if t.DType == "U32" && bits < 16 {
		return int64(float64(n) * 32 / bits)
	}
	return n
}

func layerKinds(cfg modelConfig, n int) []attnKind {
	out := make([]attnKind, n)
	if lt, ok := cfg["layer_types"].([]any); ok && len(lt) == n {
		for i, v := range lt {
			switch s, _ := v.(string); {
			case strings.Contains(s, "linear"):
				out[i] = linearAttn
			case strings.Contains(s, "sliding"), strings.Contains(s, "local"):
				out[i] = slidingAttn
			}
		}
		return out
	}
	if ids, ok := cfg["local_layer_ids"].([]any); ok {
		for _, v := range ids {
			if f, ok := v.(float64); ok && int(f) < n {
				out[int(f)] = slidingAttn
			}
		}
	}
	return out
}

// --- the command --------------------------------------------------------------

func speedCmd(ctx context.Context, c *vast.Client, args []string, out io.Writer) error {
	fs := flag.NewFlagSet("speed", flag.ContinueOnError)
	var f filters
	f.register(fs)
	rev := fs.String("rev", "main", "the model's revision")
	ctxLen := fs.Int64("context", 16384, "a stream's tokens in context while it decodes, on average")
	target := fs.Float64("speed", 0, "the least tok/s a stream must keep (an API host's speed); 0 packs the card")
	orModel := fs.String("openrouter", "", "an OpenRouter model id: its cheapest host's prices, to compare")
	price := fs.Float64("price", 0, "an API's $ a million output tokens, to compare (--openrouter reads it)")
	priceIn := fs.Float64("price-in", 0, "an API's $ a million input tokens, to compare (--openrouter reads it)")
	streams := fs.Int("streams", 0, "streams to serve at once: boxes needed")
	batch := fs.Int("batch", 0, "estimate at exactly this many streams decoding together")
	kvBytes := fs.Int64("kv-bytes", 2, "bytes a cached key or value element (2: bf16)")
	split := fs.String("split", splitTensor, "how a machine's GPUs share the model: tensor (every GPU on every layer) or layers (whole layers a GPU, in turn)")
	reserve := fs.Float64("reserve", 2, "GB a card keeps besides weights and caches (CUDA context, buffers)")
	var model string
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		model, args = args[0], args[1:]
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if model == "" && fs.NArg() == 1 {
		model = fs.Arg(0)
	} else if fs.NArg() > 0 {
		model = ""
	}
	if *split != splitTensor && *split != splitLayers {
		return fmt.Errorf("--split %q: tensor or layers", *split)
	}
	if model == "" {
		return errors.New("usage: hyperscalr speed MODEL [--rev R] [--context N] [--speed TOK/S] [--price $/M] [--streams N] [filters]")
	}
	hc := &http.Client{Timeout: 60 * time.Second}
	m, err := loadModel(ctx, hc, model, *rev)
	if err != nil {
		return err
	}
	p, err := buildProfile(m, *kvBytes)
	if err != nil {
		return err
	}
	api := apiPrice{out: *price, in: *priceIn}
	if *orModel != "" {
		if api, err = cheapestOpenRouter(ctx, hc, *orModel); err != nil {
			return err
		}
	}
	os, err := c.Offers(ctx, f.selectors())
	if err != nil {
		return err
	}
	printProfile(out, p, *ctxLen)
	if api.host != "" {
		fmt.Fprintf(out, "OpenRouter's cheapest host for %s: %s (%s), $%.4g/M in, $%.4g/M out\n", *orModel, api.host, api.quantization, api.in, api.out)
	}
	printSpeeds(out, p, os, *ctxLen, *reserve*1e9, *target, api, *streams, *batch, *split)
	return nil
}

func printProfile(out io.Writer, p *profile, ctx int64) {
	passes := 0
	for _, l := range p.layers {
		passes += l.passes
	}
	fmt.Fprintf(out, "%s@%.7s: weights %.2f GB, %d layers (%d passes a token)", p.repo, p.sha, float64(p.resident)/1e9, len(p.layers), passes)
	if p.nExperts > 0 {
		fmt.Fprintf(out, ", %d experts, %d a token", p.nExperts, p.k)
	}
	fmt.Fprintf(out, ", %.2fB active params\n", p.activeParams/1e9)
	fmt.Fprintf(out, "a step reads %.2f GB for 1 stream, %.2f GB for 32; a stream's cache at %d tokens: %.2f GB, %.2f GB read a step\n",
		p.stepBytes(1, ctx)/1e9, p.stepBytes(32, ctx)/1e9, ctx, float64(p.cacheSize(ctx))/1e9, float64(p.cacheRead(ctx))/1e9)
}

func printSpeeds(out io.Writer, p *profile, os []vast.Offer, ctx int64, reserve, target float64, api apiPrice, streams, batch int, split string) {
	w := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprint(w, "OFFER\tGPU\t$/H\tGB\tGB/S\tSTREAMS\tTOK/S A STREAM\tTOK/S BOX\tBOUND\t$/M OUT")
	if api.out > 0 {
		fmt.Fprint(w, "\tVS API OUT")
	}
	fmt.Fprint(w, "\t$/M IN")
	if api.in > 0 {
		fmt.Fprint(w, "\tVS API IN")
	}
	if streams > 0 {
		fmt.Fprintf(w, "\tBOXES FOR %d", streams)
	}
	fmt.Fprintln(w)
	for _, o := range os {
		cd := offerCard(o, split)
		e := p.at(cd, ctx, reserve, target)
		if batch > 0 && batch <= e.maxStreams {
			e = p.fixed(cd, ctx, batch, e.maxStreams)
		}
		fmt.Fprintf(w, "%d\t%d× %s\t%.2f\t%.0f\t%.0f\t", o.ID, o.NumGPUs, o.GPUName, o.DPHTotal, o.GPURAMGB(), o.GPUMemBW)
		if e.streams == 0 {
			why := "does not fit"
			if e.maxStreams > 0 {
				why = fmt.Sprintf("under %.0f tok/s", target)
			}
			fmt.Fprintf(w, "0\t%s\t\t\t\t\n", why)
			continue
		}
		cost, costIn := perMillion(o.DPHTotal, e.box), perMillion(o.DPHTotal, e.prefill)
		fmt.Fprintf(w, "%d/%d\t%.1f\t%.0f\t%s\t%.3f", e.streams, e.maxStreams, e.stream, e.box, e.bound, cost)
		if api.out > 0 {
			fmt.Fprintf(w, "\t%s", versus(cost, api.out))
		}
		fmt.Fprintf(w, "\t%.3f", costIn)
		if api.in > 0 {
			fmt.Fprintf(w, "\t%s", versus(costIn, api.in))
		}
		if streams > 0 {
			fmt.Fprintf(w, "\t%d", (streams+e.streams-1)/e.streams)
		}
		fmt.Fprintln(w)
	}
	w.Flush()
	fmt.Fprintln(out, "$/M IN: prefill at the card's FLOPS, every input token new (no prefix reuse). VS API: the card's $/M over the API's; under 1× is cheaper.")
	fmt.Fprintln(out, "STREAMS: decoding together / most that fit. A ceiling from the card's measured bandwidth and FLOPS; an engine reaches a share of it.")
}
