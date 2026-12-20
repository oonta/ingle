use std::sync::atomic::{AtomicU64, Ordering};

/// Histogram buckets from the specification, in seconds.
pub const BUCKETS: [f64; 11] = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];

/// Process metrics. HTTP and the scheduler thread both write.
pub struct Metrics {
    pub up: AtomicU64,
    pub queue_waiting: AtomicU64,
    pub sequences_active: AtomicU64,
    pub kv_blocks: AtomicU64,
    pub kv_blocks_free: AtomicU64,
    pub preemptions: AtomicU64,
    pub tokens_prompt: AtomicU64,
    pub tokens_generated: AtomicU64,
    pub requests_stop: AtomicU64,
    pub requests_length: AtomicU64,
    pub requests_cancel: AtomicU64,
    pub requests_rejected: AtomicU64,
    pub disconnects: AtomicU64,
    ttft: Histogram,
    tpot: Histogram,
}

struct Histogram {
    buckets: [AtomicU64; 11],
    inf: AtomicU64,
    sum_bits: AtomicU64,
    count: AtomicU64,
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            up: AtomicU64::new(0),
            queue_waiting: AtomicU64::new(0),
            sequences_active: AtomicU64::new(0),
            kv_blocks: AtomicU64::new(0),
            kv_blocks_free: AtomicU64::new(0),
            preemptions: AtomicU64::new(0),
            tokens_prompt: AtomicU64::new(0),
            tokens_generated: AtomicU64::new(0),
            requests_stop: AtomicU64::new(0),
            requests_length: AtomicU64::new(0),
            requests_cancel: AtomicU64::new(0),
            requests_rejected: AtomicU64::new(0),
            disconnects: AtomicU64::new(0),
            ttft: Histogram::new(),
            tpot: Histogram::new(),
        }
    }

    pub fn observe_ttft(&self, seconds: f64) {
        self.ttft.observe(seconds);
    }

    pub fn observe_tpot(&self, seconds: f64) {
        self.tpot.observe(seconds);
    }

    pub fn finish(&self, reason: &str, prompt_tokens: u32, completion_tokens: u32) {
        self.tokens_prompt
            .fetch_add(u64::from(prompt_tokens), Ordering::Relaxed);
        self.tokens_generated
            .fetch_add(u64::from(completion_tokens), Ordering::Relaxed);
        match reason {
            "length" => {
                self.requests_length.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.requests_stop.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        gauge(&mut out, "infer_up", self.up.load(Ordering::Relaxed));
        gauge(
            &mut out,
            "infer_queue_waiting",
            self.queue_waiting.load(Ordering::Relaxed),
        );
        gauge(
            &mut out,
            "infer_sequences_active",
            self.sequences_active.load(Ordering::Relaxed),
        );
        gauge(
            &mut out,
            "infer_kv_blocks",
            self.kv_blocks.load(Ordering::Relaxed),
        );
        gauge(
            &mut out,
            "infer_kv_blocks_free",
            self.kv_blocks_free.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "infer_preemptions_total",
            self.preemptions.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "infer_tokens_prompt_total",
            self.tokens_prompt.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "infer_tokens_generated_total",
            self.tokens_generated.load(Ordering::Relaxed),
        );
        out.push_str("# TYPE infer_requests_total counter\n");
        labeled(
            &mut out,
            "infer_requests_total",
            "stop",
            self.requests_stop.load(Ordering::Relaxed),
        );
        labeled(
            &mut out,
            "infer_requests_total",
            "length",
            self.requests_length.load(Ordering::Relaxed),
        );
        labeled(
            &mut out,
            "infer_requests_total",
            "cancel",
            self.requests_cancel.load(Ordering::Relaxed),
        );
        labeled(
            &mut out,
            "infer_requests_total",
            "rejected",
            self.requests_rejected.load(Ordering::Relaxed),
        );
        self.ttft.render(&mut out, "infer_ttft_seconds");
        self.tpot.render(&mut out, "infer_tpot_seconds");
        counter(
            &mut out,
            "infer_client_disconnects_total",
            self.disconnects.load(Ordering::Relaxed),
        );
        out
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Histogram {
    fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            inf: AtomicU64::new(0),
            sum_bits: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    fn observe(&self, seconds: f64) {
        for (index, bound) in BUCKETS.iter().enumerate() {
            if seconds <= *bound {
                self.buckets[index].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.inf.fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        loop {
            let current = self.sum_bits.load(Ordering::Relaxed);
            let next = (f64::from_bits(current) + seconds).to_bits();
            if self
                .sum_bits
                .compare_exchange(current, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break;
            }
        }
    }

    fn render(&self, out: &mut String, name: &str) {
        out.push_str("# TYPE ");
        out.push_str(name);
        out.push_str(" histogram\n");
        for (index, bound) in BUCKETS.iter().enumerate() {
            out.push_str(name);
            out.push_str("_bucket{le=\"");
            out.push_str(&bound.to_string());
            out.push_str("\"} ");
            out.push_str(&self.buckets[index].load(Ordering::Relaxed).to_string());
            out.push('\n');
        }
        out.push_str(name);
        out.push_str("_bucket{le=\"+Inf\"} ");
        out.push_str(&self.inf.load(Ordering::Relaxed).to_string());
        out.push('\n');
        out.push_str(name);
        out.push_str("_sum ");
        out.push_str(&f64::from_bits(self.sum_bits.load(Ordering::Relaxed)).to_string());
        out.push('\n');
        out.push_str(name);
        out.push_str("_count ");
        out.push_str(&self.count.load(Ordering::Relaxed).to_string());
        out.push('\n');
    }
}

fn gauge(out: &mut String, name: &str, value: u64) {
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push_str(" gauge\n");
    out.push_str(name);
    out.push(' ');
    out.push_str(&value.to_string());
    out.push('\n');
}

fn counter(out: &mut String, name: &str, value: u64) {
    out.push_str("# TYPE ");
    out.push_str(name);
    out.push_str(" counter\n");
    out.push_str(name);
    out.push(' ');
    out.push_str(&value.to_string());
    out.push('\n');
}

fn labeled(out: &mut String, name: &str, code: &str, value: u64) {
    out.push_str(name);
    out.push_str("{code=\"");
    out.push_str(code);
    out.push_str("\"} ");
    out.push_str(&value.to_string());
    out.push('\n');
}
