//! What `GET /metrics` tells a monitor, in Prometheus' text form: counts and times since the start, never any text of a
//! conversation. Like /health it needs no API key.

use std::collections::BTreeMap;
use std::sync::Mutex;

/// A request the engine has: how many tokens its session holds so far, and whether it has begun to answer.
struct Live {
    tokens: usize,
    answering: bool,
}

#[derive(Default)]
struct State {
    live: BTreeMap<u64, Live>, // by request id, so the oldest is first
    finished: u64,
    failed: u64,
    generated: u64,
    prompt: u64,
    cached: u64,
    prefill_s: f64,
    queue_s: f64,
    decode_s: f64,
    ttft_s: f64,
    ttft_n: u64,
}

#[derive(Default)]
pub struct Metrics(Mutex<State>);

impl Metrics {
    pub fn started(&self, req_id: u64, prompt: usize) {
        self.0.lock().unwrap().live.insert(req_id, Live { tokens: prompt, answering: false });
    }

    /// n more tokens of a request's answer; ttft: seconds since it was sent, with its first ones.
    pub fn tokens(&self, req_id: u64, n: usize, ttft: Option<f64>) {
        let mut s = self.0.lock().unwrap();
        s.generated += n as u64;
        if let Some(t) = ttft {
            s.ttft_s += t;
            s.ttft_n += 1;
        }
        if let Some(l) = s.live.get_mut(&req_id) {
            l.tokens += n;
            l.answering = true;
        }
    }

    /// The request is done: its prompt tokens, how many of them came from the cache, and the engine's times.
    pub fn finished(&self, req_id: u64, prompt: usize, cached: usize, queue_us: u64, prefill_us: u64, decode_us: u64) {
        let mut s = self.0.lock().unwrap();
        s.live.remove(&req_id);
        s.finished += 1;
        s.prompt += prompt as u64;
        s.cached += cached as u64;
        s.queue_s += queue_us as f64 / 1e6;
        s.prefill_s += prefill_us as f64 / 1e6;
        s.decode_s += decode_us as f64 / 1e6;
    }

    /// The request ended without an answer: an engine error, or its client left. Nothing if it is done already.
    pub fn ended(&self, req_id: u64) {
        let mut s = self.0.lock().unwrap();
        if s.live.remove(&req_id).is_some() {
            s.failed += 1;
        }
    }

    pub fn render(&self, max_context: Option<u32>, sessions: usize) -> String {
        let s = self.0.lock().unwrap();
        // The engine reads one prompt at a time: of the requests that have no token yet, one is being read, the others wait.
        let silent = s.live.values().filter(|l| !l.answering).count();
        let waiting = silent.saturating_sub(1);
        let context: usize = s.live.values().map(|l| l.tokens).sum();
        let mut out = String::new();
        let mut put = |kind: &str, name: &str, v: String| out.push_str(&format!("# TYPE glm54:{name} {kind}\nglm54:{name} {v}\n"));
        put("gauge", "requests_running", (s.live.len() - waiting).to_string());
        put("gauge", "requests_waiting", waiting.to_string());
        put("gauge", "context_tokens", context.to_string());
        put("gauge", "session_table_sessions", sessions.to_string());
        if let Some(m) = max_context {
            put("gauge", "max_context_tokens", m.to_string());
        }
        put("counter", "requests_finished_total", s.finished.to_string());
        put("counter", "requests_ended_early_total", s.failed.to_string());
        put("counter", "generation_tokens_total", s.generated.to_string());
        put("counter", "prompt_tokens_total", s.prompt.to_string());
        put("counter", "prompt_tokens_cached_total", s.cached.to_string());
        for (name, sum, n) in [
            ("time_to_first_token_seconds", s.ttft_s, s.ttft_n),
            ("request_queue_seconds", s.queue_s, s.finished),
            ("request_prefill_seconds", s.prefill_s, s.finished),
            ("request_decode_seconds", s.decode_s, s.finished),
        ] {
            out.push_str(&format!("# TYPE glm54:{name} summary\nglm54:{name}_sum {sum}\nglm54:{name}_count {n}\n"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(text: &str, name: &str) -> f64 {
        let line = text.lines().find(|l| l.starts_with(&format!("glm54:{name} "))).unwrap_or_else(|| panic!("no {name}"));
        line.rsplit(' ').next().unwrap().parse().unwrap()
    }

    #[test]
    fn counts() {
        let m = Metrics::default();
        for (id, prompt) in [(1, 1000), (2, 50), (3, 60)] {
            m.started(id, prompt);
        }
        let t = m.render(Some(4096), 7);
        assert_eq!((value(&t, "requests_running"), value(&t, "requests_waiting")), (1., 2.), "one is read, two wait");
        assert_eq!((value(&t, "context_tokens"), value(&t, "max_context_tokens"), value(&t, "session_table_sessions")), (1110., 4096., 7.));
        m.tokens(1, 4, Some(2.));
        m.tokens(1, 3, None);
        let t = m.render(None, 0);
        assert_eq!((value(&t, "requests_running"), value(&t, "requests_waiting")), (2., 1.), "one answers, one is read, one waits");
        assert_eq!((value(&t, "context_tokens"), value(&t, "generation_tokens_total")), (1117., 7.));
        m.finished(1, 1000, 400, 500_000, 1_500_000, 250_000);
        m.ended(1); // the request is dropped after its end: counted once
        m.ended(2);
        let t = m.render(None, 0);
        assert_eq!((value(&t, "requests_finished_total"), value(&t, "requests_ended_early_total")), (1., 1.));
        assert_eq!((value(&t, "prompt_tokens_total"), value(&t, "prompt_tokens_cached_total")), (1000., 400.));
        assert_eq!((value(&t, "request_prefill_seconds_sum"), value(&t, "time_to_first_token_seconds_count")), (1.5, 1.));
        assert_eq!((value(&t, "requests_running"), value(&t, "requests_waiting")), (1., 0.));
    }
}
