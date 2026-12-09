#!/usr/bin/env python3
"""
Collect diverse on-policy completions from Qwen4-35B-A3B-Q4X-min served by splash-qwen4.
Strictly excludes any bench_v2 (lock-free ring buffer, KV-cache/MoE/spec-decode essay,
ctx_12k needle) or HumanEval prompts to guarantee zero benchmark contamination.
"""
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL_DIR = Path("./models/Qwen4-35B-A3B-Q4X-min")
BUNDLE = Path("./bundles/flint")
OUT_DIR = Path(".")
OUT_JSONL = OUT_DIR / "onpolicy_data.jsonl"
PORT = 8001


def build_prompt_bank():
    """Build 240 diverse prompts across coding, prose, math/reasoning, and long-context QA."""
    prompts = []

    # --- 1. Coding (96 prompts) ---
    code_topics = [
        ("Python", "an intrusive doubly-linked list with O(1) splice and split"),
        ("Python", "a deterministic finite automaton (DFA) matcher supporting ., *, +, and ?"),
        ("Python", "an async token-bucket rate limiter with per-key burst and refill"),
        ("Python", "a persistent copy-on-write red-black tree with path copying"),
        ("Python", "a streaming JSON Lines parser that recovers gracefully from malformed lines"),
        ("Python", "a Tarjan strongly connected components and condensation DAG builder"),
        ("Python", "a compact tries / radix tree for longest-prefix IPv4 routing lookup"),
        ("Python", "a pull-based lazy query executor supporting filter, hash-join, and group-by"),
        ("Python", "an event-sourced ledger with snapshot compaction and idempotent replay"),
        ("Python", "a cron expression parser and next-occurrence iterator handling DST transitions"),
        ("Python", "a min-cost max-flow solver using successive shortest augmenting paths with potentials"),
        ("Python", "a topological task scheduler with priority queues and cancellation propagation"),
        ("Python", "a Bloom filter with optimal hash count estimation and serialization"),
        ("Python", "a Myers diff algorithm producing unified patch hunks"),
        ("Python", "a simple Pratt top-down operator precedence expression parser and AST evaluator"),
        ("Python", "a hierarchical timing wheel for millions of low-overhead timers"),
        ("Python", "a consistent hashing ring with bounded-load virtual nodes"),
        ("Python", "a Fenwick tree (Binary Indexed Tree) supporting range updates and range queries"),
        ("Python", "a zero-dependency HTTP/1.1 chunked transfer decoder state machine"),
        ("Python", "a rope data structure supporting O(log n) insert, delete, and substring slice"),
        ("Python", "a deterministic discrete-event simulator for an M/M/k queueing network"),
        ("Python", "a Hindley-Milner type inference engine for a mini ML language"),
        ("Python", "a suffix array and Kasai LCP array builder for fast substring search"),
        ("Python", "a WAL (write-ahead log) with CRC32 framing and crash-recovery truncation"),
        ("C++20", "a slab memory allocator with size classes and intrusive free lists"),
        ("C++20", "a SwissTable-style open-addressing hash map using 16-byte control metadata"),
        ("C++20", "a compile-time fixed-capacity small-vector with trivial-relocation optimization"),
        ("C++20", "a work-stealing deque (Chase-Lev) with explicit memory ordering comments"),
        ("C++20", "a zero-copy CSV tokenizer returning std::string_view fields with RFC 4180 quotes"),
        ("C++20", "a B+ tree on fixed 4KB pages with split/merge and leaf sibling pointers"),
        ("C++20", "an LZ77 sliding-window compressor and decompressor with hash-chain matching"),
        ("C++20", "a fast varint and delta-of-delta integer codec for time-series timestamps"),
        ("C++20", "a coroutine-based generator and cooperative task scheduler"),
        ("C++20", "a SIMD-friendly structure-of-arrays particle physics Verlet integrator"),
        ("C++20", "an ELF64 header and section table inspector with bounds validation"),
        ("C++20", "a generational arena (slot map) preventing ABA handle reuse bugs"),
        ("Rust", "a borrowing-safe arena-allocated AST with span tracking and pretty diagnostics"),
        ("Rust", "an async bounded MPMC channel built on Mutex, Condvar, and Waker slots"),
        ("Rust", "a zero-allocation RESP3 Redis wire protocol incremental parser"),
        ("Rust", "an LSM-tree memtable and SSTable two-way merge iterator"),
        ("Rust", "a lock-striped concurrent LRU cache sharded by key hash"),
        ("Rust", "a recursive-descent TOML subset parser returning structured error spans"),
        ("Rust", "a bit-packed roaring-bitmap container supporting union and intersection"),
        ("Rust", "a monotonic ULID generator with cryptographic randomness and lexicographic sort"),
        ("Rust", "a non-blocking epoll/kqueue echo server abstraction over raw fds"),
        ("Rust", "a deterministic Raft log replication state machine without IO"),
        ("Rust", "a streaming SHA-256 implementation from scratch matching FIPS 180-4"),
        ("Rust", "a weighted fair queueing packet scheduler for multi-tenant traffic"),
        ("Go", "a singleflight request coalescer with context cancellation and panic recovery"),
        ("Go", "a circuit breaker middleware with half-open probing and sliding window stats"),
        ("Go", "a fan-out/fan-in worker pool with backpressure and structured error aggregation"),
        ("Go", "a DNS wire-format encoder and decoder supporting name compression pointers"),
        ("Go", "a leaky-bucket gRPC interceptor with Prometheus-style histogram metrics"),
        ("Go", "a merkle tree builder and compact inclusion proof verifier"),
        ("Go", "a graceful shutdown supervisor managing dependency-ordered background services"),
        ("Go", "a disk-backed ring-log rotating file writer with atomic fsync checkpoints"),
        ("TypeScript", "a reactive signal/computed/effect dependency graph with glitch-free topological updates"),
        ("TypeScript", "a schema validator with static type inference (like a mini Zod)"),
        ("TypeScript", "a virtualized table viewport calculator handling variable row heights"),
        ("TypeScript", "an optimistic-UI state reducer with server reconciliation and rollback"),
        ("TypeScript", "a CRDT LWW-Element-Set and RGA text sequence for collaborative editing"),
        ("TypeScript", "a WebSocket reconnect manager with jittered exponential backoff and heartbeat"),
        ("TypeScript", "a tiny JSX virtual DOM diff and patch engine with keyed list reconciliation"),
        ("TypeScript", "an IndexedDB typed transaction wrapper with schema migration runner"),
        ("SQL (PostgreSQL)", "a gap-and-island sessionization query with rolling 7-day active user retention"),
        ("SQL (PostgreSQL)", "a double-entry accounting ledger schema with balance invariants and audit triggers"),
        ("SQL (PostgreSQL)", "a recursive CTE bill-of-materials cost rollup with cycle detection"),
        ("SQL (PostgreSQL)", "a multi-tenant row-level security design with composite indexing strategy"),
        ("SQL (PostgreSQL)", "a FIFO inventory lot-matching allocation query using window functions"),
        ("SQL (PostgreSQL)", "a time-weighted average price (TWAP) calculation over irregular tick intervals"),
        ("Metal / MSL", "a parallel prefix sum (Blelloch scan) kernel using simd_prefix_exclusive_sum"),
        ("Metal / MSL", "a tiled 2D separable Gaussian blur compute shader using threadgroup memory"),
        ("Metal / MSL", "a radix sort histogram and scatter pass for 32-bit unsigned keys"),
        ("Metal / MSL", "a sparse CSR matrix-vector multiply kernel with simdgroup reduction"),
        ("Metal / MSL", "a fused layer normalization + GELU residual compute kernel in fp16/fp32"),
        ("Metal / MSL", "a bitonic sort network inside threadgroup memory for 512 key-value pairs"),
        ("Bash / POSIX shell", "a safe atomic deploy script with flock locking, health check, and rollback"),
        ("Bash / POSIX shell", "a log-rotation and zstd archival pipeline handling filenames with spaces"),
        ("Python", "a unit-testable state machine for TCP connection establishment and teardown"),
        ("Python", "an exact cover solver using Knuth's Algorithm X and Dancing Links (DLX)"),
        ("Python", "a minimal bytecode VM with stack frames, closures, and mark-and-sweep GC"),
        ("Python", "a Kalman filter for 2D constant-velocity object tracking from noisy GPS"),
        ("C++20", "a fixed-point Q16.16 math library with saturating arithmetic and fast sqrt"),
        ("C++20", "a wait-free single-writer multi-reader seqlock for small telemetry structs"),
        ("Rust", "a compact interval tree for overlapping calendar event queries"),
        ("Rust", "a zero-copy binary framing protocol with length-prefix and XXHash checksum"),
        ("Go", "an adaptive concurrency limiter using Little's Law and AIMD feedback"),
        ("Go", "a parallel directory tree checksum tool with bounded file descriptors"),
        ("TypeScript", "a deterministic seeded PRNG (xoshiro128**) with weighted alias sampling"),
        ("TypeScript", "a command-palette fuzzy matcher with camelCase and boundary scoring"),
        ("Python", "a SQLite-backed job queue with visibility timeouts, retries, and dead-lettering"),
        ("Python", "a quadtree spatial index for fast k-nearest-neighbor and bounding-box queries"),
        ("C++20", "an intrusive reference-counted smart pointer with weak-count control block"),
        ("Rust", "a streaming XML/HTML tag balancer and sanitizer for untrusted markup"),
        ("Go", "a structured JSON logger with zero-allocation hot path using sync.Pool"),
        ("Python", "a symbolic differentiation engine supporting chain, product, and quotient rules"),
    ]
    for i, (lang, topic) in enumerate(code_topics):
        style = [
            f"Implement {topic} in {lang}. Include clean types, edge-case handling, and brief inline comments explaining invariants.",
            f"Write a production-quality {lang} implementation of {topic}. Walk through the time/space complexity briefly after the code.",
            f"Design and code {topic} in {lang}, keeping the code concise, self-contained, and idiomatic, followed by two quick usage examples.",
        ][i % 3]
        prompts.append({"id": f"code_{i:03d}", "domain": "code", "prompt": style, "max_tokens": 512, "temp": 0.0 if i % 7 != 0 else 0.5})

    # --- 2. Technical & General Prose (84 prompts) ---
    prose_topics = [
        "Explain how modern NVMe SSDs manage wear leveling, garbage collection, and write amplification through the Flash Translation Layer.",
        "Compare B-trees, LSM-trees, and BW-trees for write-heavy transactional storage engines, highlighting read/write/space amplification trade-offs.",
        "Describe how Linux virtual memory handles copy-on-write forks, page faults, transparent huge pages, and TLB shootdowns on multicore CPUs.",
        "Walk through the TLS 1.3 handshake step by step, explaining how 1-RTT forward secrecy and 0-RTT resumption work and where replay risks arise.",
        "Explain how PostgreSQL MVCC works under the hood, including transaction IDs, tuple visibility rules, HOT updates, and autovacuum wraparound prevention.",
        "Contrast Raft and Multi-Paxos consensus protocols in terms of leader election, log compaction, membership changes, and tail latency.",
        "Explain CPU out-of-order execution: reorder buffers, register renaming, Tomasulo reservation stations, branch prediction, and store-to-load forwarding.",
        "Describe how QUIC improves upon TCP+TLS over lossy mobile networks, covering head-of-line blocking, connection migration, and congestion control.",
        "Explain how garbage collectors in JVM (G1 and ZGC) achieve sub-millisecond pause times using colored pointers, load barriers, and concurrent compaction.",
        "Analyze how modern compilers perform SSA construction, escape analysis, loop invariant code motion, and vectorization.",
        "Explain the CAP theorem and PACELC framework with concrete architectural examples from DynamoDB, Spanner, and FoundationDB.",
        "Describe how Git stores commits, trees, blobs, packfiles, delta compression, and multi-pack indexes on disk.",
        "Explain how container isolation works on Linux using namespaces, cgroups v2, seccomp-BPF, overlayfs, and pivot_root.",
        "Describe how DNSSEC establishes a chain of trust from the root zone to authoritative records, and why NSEC3 was introduced.",
        "Explain how modern OLED and microLED displays differ from mini-LED LCDs in subpixel layout, PWM dimming, burn-in physics, and HDR tone mapping.",
        "Explain how lithium-ion batteries degrade over calendar life and cycle life: SEI layer growth, lithium plating, cathode cracking, and BMS state-of-health estimation.",
        "Describe how CRISPR-Cas9 gene editing works molecularly, comparing NHEJ, HDR, base editing, and prime editing.",
        "Explain how human circadian rhythms are regulated by melanopsin, the suprachiasmatic nucleus, melatonin signaling, and peripheral clocks.",
        "Analyze how central banks transmit monetary policy through policy rates, open market operations, bank lending channels, and yield curve expectations.",
        "Explain the economics of two-sided marketplace platforms: cross-side network effects, cold-start strategies, take rates, and multi-homing.",
        "Compare the fiscal and operational trade-offs of high-speed rail versus regional aviation over 300 to 800 kilometer corridors.",
        "Explain how GPS receivers achieve meter-level positioning using trilateration, atomic clock bias solving, ephemeris data, and relativistic corrections.",
        "Describe how synthetic aperture radar (SAR) produces high-resolution terrain imagery through cloud cover and darkness.",
        "Explain how modern jet turbofan engines balance bypass ratio, turbine inlet temperature, compressor surge margins, and acoustic noise.",
        "Explain how mRNA vaccines elicit adaptive immunity from lipid nanoparticle endocytosis through MHC presentation and germinal center affinity maturation.",
        "Describe the physics of superconducting qubits versus trapped-ion qubits, focusing on coherence times, gate fidelities, and cryostat scaling bottlenecks.",
        "Explain how acoustic noise cancellation headphones combine feedforward microphones, feedback error mics, and adaptive LMS filters.",
        "Write an engineering design document for a multi-region feature flag evaluation service targeting <2ms p99 latency and 99.995% availability.",
        "Write a clear incident postmortem for a cascading retry storm caused by an expired internal TLS certificate during peak traffic.",
        "Explain how database query optimizers estimate join cardinality using histograms, HyperLogLog, and correlation statistics, and why plan regressions happen.",
        "Compare event-driven microservices with modular monoliths for a 25-engineer SaaS team scaling from 10k to 500k daily active users.",
        "Explain how WebAssembly's linear memory, capability-based WASI imports, and component model enable safe multi-language sandboxing.",
        "Describe how zero-knowledge SNARKs turn arbitrary computations into arithmetic circuits, R1CS constraints, and succinct polynomial commitments.",
        "Explain how modern video codecs (AV1 and HEVC) achieve high compression via intra prediction, motion vectors, transform coding, and entropy coding.",
        "Explain how audio perceptual codecs like Opus combine SILK linear prediction and CELT MDCT modes for low-latency speech and music.",
        "Describe how color management works end to end across sRGB, Display P3, Rec. 2020, ICC profiles, and perceptual rendering intents.",
        "Explain how Kubernetes scheduling, kubelet pod lifecycle, CNI networking, and etcd watch compaction interact in a 1,000-node cluster.",
        "Describe how eBPF verifier safety checks work and how production teams use eBPF for continuous profiling and L4 load balancing.",
        "Explain the mathematics and intuition behind Kalman filters, particle filters, and factor-graph SLAM in autonomous mobile robotics.",
        "Compare actor-model concurrency (Erlang/Elixir) with structured concurrency (Swift/Kotlin/Go) for fault-tolerant network services.",
        "Explain how modern relational columnar formats like Apache Parquet and Vortex organize row groups, dictionary encoding, bit-packing, and zone maps.",
        "Describe how distributed tracing systems (OpenTelemetry) handle context propagation, tail-based sampling, and high-cardinality span storage.",
        "Explain how forward error correction codes (Reed-Solomon and LDPC) recover lost packets in deep-space telemetry and erasure-coded object storage.",
        "Explain how supply-chain security standards like SLSA, Sigstore, and SBOMs protect software build pipelines against dependency compromise.",
        "Describe how ocean thermohaline circulation redistributes global heat and how salinity and density gradients drive deep-water formation.",
        "Explain how immune checkpoint inhibitors (anti-PD-1 and anti-CTLA-4) reactivate T-cell responses against tumors and why immune-related adverse events occur.",
        "Explain how modern bridge engineering chooses between suspension, cable-stayed, arch, and box-girder spans based on geology, wind, and span length.",
        "Describe how precision agriculture uses multispectral satellite imagery, soil moisture telemetry, and variable-rate irrigation to cut fertilizer runoff.",
        "Explain how historical printing press standardization transformed scientific reproducibility, vernacular literacy, and early copyright law.",
        "Compare ancient Roman hydraulic concrete chemistry with modern Portland cement, explaining pozzolanic reactions and self-healing lime clasts.",
        "Explain how double-entry bookkeeping enabled joint-stock enterprises, credit markets, and modern financial auditing.",
        "Write a practical technical guide to diagnosing tail-latency spikes in a Go HTTP service using pprof, execution traces, and Linux perf.",
        "Write a practical guide to designing backwards-compatible REST and Protobuf APIs across rolling zero-downtime deployments.",
        "Explain how database connection pooling (PgBouncer transaction vs session pooling) interacts with prepared statements and advisory locks.",
        "Explain how floating-point IEEE 754 arithmetic causes catastrophic cancellation, rounding drift, and subnormal slowdowns, with mitigation techniques.",
        "Describe how modern browsers turn HTML, CSS, and JS into pixels: DOM, CSSOM, layout, paint, compositing layers, and main-thread scheduling.",
        "Explain how passkeys (WebAuthn / FIDO2) eliminate phishing using origin-bound public-key cryptography and synced authenticator credentials.",
        "Describe how differential privacy calibrates Laplace and Gaussian noise to query sensitivity and tracks cumulative privacy budget.",
        "Explain how optical fiber networks achieve multi-terabit capacity via DWDM, coherent QAM modulation, erbium-doped amplifiers, and dispersion compensation.",
        "Explain how wind turbine blade aerodynamics balance tip-speed ratio, Betz limit, pitch feathering, and structural fatigue over a 25-year life.",
        "Describe how geothermal binary-cycle power plants and enhanced geothermal systems (EGS) generate baseload electricity with low surface footprint.",
        "Explain how human memory consolidation shifts episodic traces from hippocampal indexing to distributed neocortical networks during slow-wave sleep.",
        "Compare utilitarian, deontological, and virtue-ethics frameworks when evaluating autonomous vehicle edge-case decision policies.",
        "Explain how urban transit-oriented development reduces per-capita emissions, land-use fragmentation, and municipal infrastructure maintenance costs.",
        "Describe how music acoustics produces timbre through harmonic overtone series, attack transients, formants, and sympathetic resonance.",
        "Explain how chess engines evolved from alpha-beta search with handcrafted evaluation to NNUE incremental neural evaluators and MCTS.",
        "Describe how real-time ray tracing uses bounding volume hierarchies (BVH), surface area heuristics, and spatiotemporal denoising.",
        "Explain how font rendering pipelines perform Bezier rasterization, hinting, subpixel antialiasing, and signed-distance-field (SDF) glyph caching.",
        "Describe how modern package managers (uv, pnpm, Cargo) solve SAT dependency resolution, content-addressable hardlink stores, and deterministic lockfiles.",
        "Explain how time synchronization works across datacenters using NTP, PTP (IEEE 1588), atomic holdover oscillators, and bounded clock uncertainty.",
        "Write a crisp architectural comparison of pull-based vs push-based metrics pipelines (Prometheus vs OpenTelemetry) for ephemeral serverless workloads.",
        "Explain how static analyzers detect null-dereference, use-after-free, and taint-flow vulnerabilities using abstract interpretation and symbolic execution.",
        "Describe how memory-mapped IO (mmap) interacts with the OS page cache, dirty-page writeback throttling, SIGBUS errors, and direct IO (O_DIRECT).",
        "Explain how modern search engines blend BM25 lexical retrieval, dense vector HNSW indexes, reciprocal rank fusion, and cross-encoder reranking.",
        "Describe how satellite constellations in low Earth orbit handle inter-satellite laser links, Doppler shift compensation, and ground-station handoffs.",
        "Explain how semiconductor EUV lithography generates 13.5nm light from tin droplets, uses Bragg multilayer mirrors, and manages stochastic resist defects.",
        "Describe how chiplet packaging technologies (CoWoS, EMIB, hybrid bonding) overcome reticle limits while managing thermal density and die-to-die bandwidth.",
        "Explain how modern audio DAWs achieve glitch-free real-time DSP mixing using lock-free audio callbacks, ring-free double buffering, and PDC latency compensation.",
        "Describe how compiler linkers (lld and mold) speed up large C++ builds through parallel symbol resolution, ICF, and concurrent section relocation.",
        "Explain how distributed file systems like Ceph map objects to storage nodes with CRUSH, maintain peering consistency, and recover from OSD failures.",
        "Write a clear explanation of how options pricing works conceptually via Black-Scholes, implied volatility smiles, delta hedging, and gamma risk.",
        "Explain how agricultural nitrogen fixation works both biologically via Rhizobium nitrogenase and industrially via the Haber-Bosch process.",
        "Describe how coral reef ecosystems maintain symbiosis with zooxanthellae and how thermal anomalies trigger oxidative bleaching cascades.",
        "Write a clear executive summary comparing build-vs-buy trade-offs for internal developer platforms at a mid-sized fintech company.",
    ]
    for i, p in enumerate(prose_topics):
        prompts.append({"id": f"prose_{i:03d}", "domain": "prose", "prompt": p, "max_tokens": 512, "temp": 0.0 if i % 6 != 0 else 0.6})

    # --- 3. Math, Logic & Structured Reasoning (36 prompts) ---
    math_prompts = [
        "Prove that there are infinitely many primes congruent to 3 mod 4, clearly stating every divisibility step.",
        "Derive the closed-form formula for the sum of squares 1^2 + 2^2 + ... + n^2 using both telescoping sums and induction.",
        "Compute the expected number of coin flips needed to observe the pattern HTH for a fair coin using a Markov chain system of equations.",
        "Solve the recurrence T(n) = 2T(n/2) + n log n rigorously using recursion trees and verify the tight Theta bound.",
        "Given a biased coin with unknown probability p of heads, explain von Neumann's extractor and derive its expected bits per flip.",
        "Derive the eigenvalues and eigenvectors of a 2x2 symmetric matrix [[a, b], [b, c]] and show orthogonality when distinct.",
        "Explain Bayes' theorem with a concrete medical screening example (prevalence 0.5%, sensitivity 99%, specificity 98%) and calculate both PPV and NPV.",
        "Prove by contradiction that sqrt(3) + sqrt(5) is irrational.",
        "Derive the Shannon entropy of a geometric distribution Geometric(p) and interpret its behavior as p -> 0 and p -> 1.",
        "Solve the ordinary differential equation y'' - 4y' + 4y = e^(2x) with initial conditions y(0)=1, y'(0)=0.",
        "Calculate the number of ways to tile a 2xN board with 1x2 dominoes and 2x2 squares, deriving the recurrence and closed form.",
        "Prove that any connected graph with N vertices and N-1 edges is a tree, showing both acyclicity and uniqueness of paths.",
        "Explain the Coupon Collector problem for N coupons: derive the exact expectation and variance, plus the asymptotic N ln N + gamma N.",
        "Derive the maximum likelihood estimator and bias-corrected variance estimator for a univariate Gaussian distribution.",
        "Show how the Hungarian algorithm solves minimum-weight bipartite matching, working through a 4x4 cost matrix step by step.",
        "Prove Cauchy-Schwarz inequality in R^n using a quadratic polynomial discriminant and state the exact equality condition.",
        "Derive the gradient and Hessian of logistic regression cross-entropy loss with L2 regularization, proving strict convexity.",
        "Solve the linear congruence system x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7) via the Chinese Remainder Theorem.",
        "Compute the integral of x^2 * e^(-x) from 0 to infinity using integration by parts and connect it to the Gamma function.",
        "Explain and prove Hall's Marriage Theorem for finite bipartite graphs using an alternating-path or inductive argument.",
        "Design a normalized JSON Schema (Draft 2020-12) for an invoice processing API supporting line items, tax rates, discounts, and multi-currency totals.",
        "Design an OpenAPI 3.1 YAML specification for a webhook subscription service with HMAC signatures, retry policies, and delivery logs.",
        "Compare time and space complexities of Dijkstra (binary heap vs Fibonacci heap), Bellman-Ford, SPFA, and Johnson's algorithm in a structured Markdown table with caveats.",
        "Solve this scheduling puzzle: 6 jobs with deadlines [2,1,2,1,3,3] and profits [100,19,27,25,15,40]. Find the optimal schedule and prove optimality via matroid/greedy exchange.",
        "Derive the formula for the volume of an n-dimensional unit ball and explain why the volume peaks at n=5 and vanishes as n -> infinity.",
        "Show how singular value decomposition (SVD) yields the best rank-k Frobenius-norm matrix approximation (Eckart-Young-Mirsky theorem).",
        "Compute the probability that a random permutation of n elements has no fixed points (derangements) and show it converges to 1/e.",
        "Analyze a 3-player sealed-bid second-price (Vickrey) auction and prove truthful bidding is a weakly dominant strategy.",
        "Derive the discrete Fourier transform (DFT) of a shifted impulse and prove Parseval's theorem for finite sequences.",
        "Explain why gradient descent on a quadratic f(x) = 1/2 x^T A x converges iff step size eta < 2 / lambda_max(A), and relate convergence rate to the condition number.",
        "Work through the simplex method on: maximize 3x + 5y subject to x <= 4, 2y <= 12, 3x + 2y <= 18, x,y >= 0.",
        "Prove that every planar graph has a vertex of degree at most 5 using Euler's formula V - E + F = 2.",
        "Derive the posterior distribution for a Beta-Binomial conjugate model and explain the effective sample size interpretation of prior parameters.",
        "Analyze the amortized O(1) cost of dynamic array doubling using both the accounting method and the potential method.",
        "Calculate the steady-state distribution and mean return times for a 3-state weather Markov chain with explicit transition matrix.",
        "Given an array of N integers, prove that any comparison-based sorting algorithm requires Omega(N log N) comparisons in the worst and average case.",
    ]
    for i, p in enumerate(math_prompts):
        prompts.append({"id": f"math_{i:03d}", "domain": "math", "prompt": p, "max_tokens": 512, "temp": 0.0})

    # --- 4. Context-grounded long-context prompts (24 prompts, ~1.5K-2.5K input tokens each) ---
    base_rfc = (
        "SERVICE ARCHITECTURE BRIEF — ORION TELEMETRY INGESTION\n"
        "1. Overview: Orion ingests structured span and metric batches from 14,000 edge gateways.\n"
        "   Each gateway emits compressed protobuf frames over gRPC every 5 seconds (max 256 KB).\n"
        "2. Partitioning: Topics are partitioned into 128 shards keyed by (tenant_id, region_code).\n"
        "   Hot tenants exceeding 8,000 events/sec automatically spill to a dedicated overflow topic\n"
        "   tagged with header `x-orion-tier: burst`, which is sampled at 10% during backpressure.\n"
        "3. Storage: Raw frames land in an NVMe write-ahead ring (retention 6 hours) before being\n"
        "   compacted every 15 minutes into Zstd-compressed Parquet files partitioned by hour.\n"
        "4. Failure Modes Observed:\n"
        "   - When shard leaders fail over during compaction, duplicate batch_id frames arrive.\n"
        "     Consumers must deduplicate using a 30-minute sliding Bloom+LRU filter keyed on\n"
        "     (tenant_id, batch_id, schema_version).\n"
        "   - Gateways on firmware < 4.2.0 occasionally emit negative monotonic timestamps after\n"
        "     NTP step corrections; ingesters clamp skew > 120s and increment metric `skew_clamped`.\n"
        "   - Memory spikes occurred when >40 tenants triggered simultaneous Parquet dictionary flushes.\n"
        "     Mitigation: stagger flush jitter by hash(tenant_id) % 180 seconds and cap concurrent\n"
        "     encoders to 8 per worker node.\n"
    )
    long_tasks = [
        "Write a detailed code review checklist and Go struct definitions for the deduplication filter described above.",
        "Design a concrete load-shedding state machine for burst-tier tenants based on the brief, with pseudocode and alert thresholds.",
        "Propose a step-by-step migration plan to upgrade 14,000 gateways off firmware < 4.2.0 while keeping skew telemetry accurate.",
        "Analyze the memory budget for an ingester node handling 128 shards and propose bounded buffer sizing formulas.",
        "Write a Python simulator script that models the 180-second staggered Parquet flush jitter and measures peak memory concurrency.",
        "Draft an SRE runbook for diagnosing duplicate batch_id alerts and NVMe ring saturation during regional failover.",
        "Identify four subtle failure modes NOT yet addressed in this architecture brief and propose concrete fixes for each.",
        "Write the protobuf v3 schema and gRPC service definition matching every requirement in the Orion brief.",
    ]
    for i in range(24):
        task = long_tasks[i % len(long_tasks)]
        # Build realistic ~1.6K-2.4K token context with varied numbered shard/incident appendices
        sections = [base_rfc]
        n_rep = 8 + (i % 5)
        for k in range(n_rep):
            shard_id = (i * 13 + k * 7) % 128
            rate = 1200 + ((i * 317 + k * 521) % 9500)
            p99 = 14 + ((i * 29 + k * 43) % 190)
            fw = "4.1.8" if (k + i) % 3 == 0 else "4.3.2"
            sections.append(
                f"\n--- Appendix Entry {k+1}: Shard {shard_id:03d} Telemetry Snapshot ---\n"
                f"region=us-west-{(k%3)+1} active_gateways={90 + (k*17)%60} firmware_mode={fw}\n"
                f"events_per_sec={rate} burst_spill={'true' if rate > 8000 else 'false'} p99_ingest_ms={p99}\n"
                f"dedup_hits_30m={40 + (k*23)%400} skew_clamped_1h={12 if fw=='4.1.8' else 0}\n"
                f"compaction_lag_s={20 + (k*31)%240} parquet_encoders_busy={1 + (k+i)%8}\n"
                f"notes: Observed transient GC pause of {15 + (k*11)%70}ms during hour rollover; "
                f"backpressure queue depth peaked at {120 + (k*89)%1800} frames before stabilizing.\n"
            )
        full_prompt = "".join(sections) + f"\n\nTask (variant {i+1}): {task}"
        prompts.append({"id": f"long_{i:03d}", "domain": "long_ctx", "prompt": full_prompt, "max_tokens": 512, "temp": 0.0})

    # Deterministic stratified train/val split: ~12.5% val per domain (30 val, 210 train)
    rng = random.Random(20261209)
    by_dom = {}
    for item in prompts:
        by_dom.setdefault(item["domain"], []).append(item)
    val_ids = set()
    for dom, items in by_dom.items():
        idxs = list(range(len(items)))
        rng.shuffle(idxs)
        n_val = max(3, round(len(items) * 0.125))
        for j in idxs[:n_val]:
            val_ids.add(items[j]["id"])
    for item in prompts:
        item["split"] = "val" if item["id"] in val_ids else "train"
    return prompts


def wait_ready(port, timeout=180):
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer distill"})
            with urllib.request.urlopen(req, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def query_one(item, model_id, port):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": item["max_tokens"],
        "temperature": item["temp"],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer distill"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = resp["choices"][0]["message"]["content"]
    usage = resp.get("usage", {})
    return {
        "id": item["id"],
        "domain": item["domain"],
        "split": item["split"],
        "temp": item["temp"],
        "prompt": item["prompt"],
        "completion": msg,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(dt, 3),
    }


def main():
    concurrency = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    prompts = build_prompt_bank()
    done_ids = set()
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])
    todo = [p for p in prompts if p["id"] not in done_ids]
    print(f"Prompt bank: {len(prompts)} total ({sum(p['split']=='val' for p in prompts)} val), {len(done_ids)} already done, {len(todo)} remaining", flush=True)
    if not todo:
        print("All prompts already collected!")
        return

    model_id = "local/qwen4-q4x-min"
    dflash_dir = "./RadixArk--Qwen4-35B-A3B-Dflash2"
    log_path = OUT_DIR / "collect_server.log"
    cmd = [
        str(BUNDLE / "python/bin/python3"),
        "-m", "install.launcher", "serve",
        "--model", model_id,
        "--model-dir", str(MODEL_DIR),
        "--draft-model", dflash_dir,
        "--port", str(PORT),
        "--api-key", "distill",
        "--max-memory", "35G",
        "--offline", "--no-webui",
    ]
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=str(BUNDLE), stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        print(f"Starting splash-qwen4 on port {PORT} (max-batch={concurrency})...", flush=True)
        if not wait_ready(PORT, timeout=240):
            raise RuntimeError(f"Server failed to start; see {log_path}")
        print("Server ready! Collecting on-policy completions...", flush=True)
        t_start = time.perf_counter()
        total_toks = 0
        completed = 0
        with open(OUT_JSONL, "a") as out_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                futs = {ex.submit(query_one, item, model_id, PORT): item for item in todo}
                for fut in concurrent.futures.as_completed(futs):
                    item = futs[fut]
                    try:
                        rec = fut.result()
                        out_f.write(json.dumps(rec) + "\n")
                        out_f.flush()
                        completed += 1
                        total_toks += rec["completion_tokens"]
                        if completed % 15 == 0 or completed == len(todo):
                            el = time.perf_counter() - t_start
                            print(f"  [{completed:3d}/{len(todo)}] {total_toks:,} tok in {el:.1f}s ({total_toks/el:.1f} agg tok/s) | last={rec['id']} ({rec['completion_tokens']} tok)", flush=True)
                    except Exception as e:
                        print(f"  ERROR on {item['id']}: {e}", flush=True)
        el = time.perf_counter() - t_start
        print(f"DONE collecting {completed} sequences ({total_toks:,} tokens) in {el:.1f}s ({total_toks/max(el,1):.1f} agg tok/s) -> {OUT_JSONL}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    main()
