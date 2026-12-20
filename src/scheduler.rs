use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use crate::generate::ModelError;
use crate::kv::{BLOCK_SIZE, BlockId, Pool};
use crate::sample::greedy_token;

/// One row the scheduler asks the model to score.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchRow {
    pub seq: u64,
    pub token_id: u32,
    pub position: u32,
    pub slot: u32,
}

/// Scores a mixed batch and returns one logit row per input row.
pub trait BatchModel {
    fn forward(&mut self, batch: &[BatchRow]) -> Result<Vec<Vec<f32>>, ModelError>;
}

/// Limits that bound one tick.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub pool_blocks: usize,
    pub max_seqs: usize,
    pub max_batch_tokens: usize,
    pub prefill_chunk: usize,
}

/// One admitted generation.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_new_tokens: u32,
    pub eos_id: u32,
    pub temperature: f32,
    pub seed: u64,
}

/// What the HTTP task reads while the sequence runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Token(u32),
    Finished { reason: &'static str },
}

/// One admitted client. The HTTP task sets `cancel` on disconnect.
pub struct Client {
    pub events: Receiver<Event>,
    pub cancel: Arc<AtomicBool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Waiting,
    Prefill,
    Running,
    Finished,
    Cancelled,
}

struct Sequence {
    id: u64,
    prompt: Vec<u32>,
    generated: Vec<u32>,
    block_table: Vec<BlockId>,
    filled_tokens: usize,
    state: State,
    max_new_tokens: u32,
    eos_id: u32,
    logits: Option<Vec<f32>>,
    pending_finish: Option<&'static str>,
    preempt_locked: bool,
    cancel: Arc<AtomicBool>,
    tx: SyncSender<Event>,
}

impl Sequence {
    fn replay_len(&self) -> usize {
        self.prompt.len() + self.generated.len()
    }
}

impl Sequence {
    fn token_at(&self, position: usize) -> u32 {
        if position < self.prompt.len() {
            self.prompt[position]
        } else {
            self.generated[position - self.prompt.len()]
        }
    }

    fn needs_block(&self) -> bool {
        self.block_table.is_empty() || self.filled_tokens == self.block_table.len() * BLOCK_SIZE
    }

    fn slot(&self) -> u32 {
        let block = self.block_table[self.filled_tokens / BLOCK_SIZE];
        let offset = self.filled_tokens % BLOCK_SIZE;
        (block.index() * BLOCK_SIZE + offset) as u32
    }
}

/// Owns the queue, the block tables, the allocator, and the model.
pub struct Scheduler<M> {
    model: M,
    limits: Limits,
    pool: Pool,
    sequences: Vec<Sequence>,
    waiting: VecDeque<usize>,
    next_id: u64,
    preemptions: u64,
}

impl<M: BatchModel> Scheduler<M> {
    pub fn new(model: M, limits: Limits) -> Option<Self> {
        let pool = Pool::new(limits.pool_blocks)?;
        Some(Self {
            model,
            limits,
            pool,
            sequences: Vec::new(),
            waiting: VecDeque::new(),
            next_id: 1,
            preemptions: 0,
        })
    }

    pub fn submit(&mut self, request: Request) -> Client {
        let (tx, rx) = sync_channel(32);
        let cancel = Arc::new(AtomicBool::new(false));
        let index = self.sequences.len();
        self.sequences.push(Sequence {
            id: self.next_id,
            prompt: request.prompt,
            generated: Vec::new(),
            block_table: Vec::new(),
            filled_tokens: 0,
            state: State::Waiting,
            max_new_tokens: request.max_new_tokens,
            eos_id: request.eos_id,
            logits: None,
            pending_finish: None,
            preempt_locked: false,
            cancel: Arc::clone(&cancel),
            tx,
        });
        self.next_id += 1;
        self.waiting.push_back(index);
        Client { events: rx, cancel }
    }

    pub fn free_blocks(&self) -> usize {
        self.pool.free_count()
    }

    pub fn preemptions(&self) -> u64 {
        self.preemptions
    }

    pub fn tick(&mut self) {
        self.reap_finished();
        self.reap_cancelled();
        let mut batch = Vec::new();
        let mut decode_at = Vec::new();
        self.collect_decode(&mut batch, &mut decode_at);
        let prefill_at = self.collect_prefill(&mut batch, &decode_at);
        let mut fresh_running = None;
        if !batch.is_empty() {
            let logits = self.model.forward(&batch).unwrap_or_default();
            fresh_running = self.apply_forward(&batch, &logits, &decode_at, prefill_at);
        }
        self.emit_ready(fresh_running);
    }

    pub fn run_until_idle(&mut self) {
        for _ in 0..10_000 {
            if self.idle() {
                return;
            }
            self.tick();
        }
    }

    #[cfg(test)]
    fn idle_for_test(&self) -> bool {
        self.idle()
    }

    fn idle(&self) -> bool {
        self.sequences.iter().all(|sequence| {
            matches!(sequence.state, State::Finished | State::Cancelled)
                && sequence.pending_finish.is_none()
        }) && self.waiting.is_empty()
    }

    fn reap_finished(&mut self) {
        for sequence in &mut self.sequences {
            if let Some(reason) = sequence.pending_finish.take() {
                sequence.state = State::Finished;
                for id in sequence.block_table.drain(..) {
                    self.pool.free(id);
                }
                let _ = sequence.tx.send(Event::Finished { reason });
            }
        }
    }

    fn reap_cancelled(&mut self) {
        self.waiting.retain(|&index| {
            !self.sequences[index]
                .cancel
                .load(std::sync::atomic::Ordering::Relaxed)
        });
        for sequence in &mut self.sequences {
            if matches!(sequence.state, State::Finished | State::Cancelled) {
                continue;
            }
            if sequence.cancel.load(std::sync::atomic::Ordering::Relaxed) {
                sequence.state = State::Cancelled;
                sequence.pending_finish = None;
                for id in sequence.block_table.drain(..) {
                    self.pool.free(id);
                }
            }
        }
    }

    fn collect_decode(&mut self, batch: &mut Vec<BatchRow>, decode_at: &mut Vec<usize>) {
        let mut order: Vec<usize> = (0..self.sequences.len()).collect();
        order.sort_by_key(|&index| self.sequences[index].id);
        for index in order {
            if batch.len() >= self.limits.max_batch_tokens {
                break;
            }
            let sequence = &self.sequences[index];
            if sequence.state != State::Running || sequence.pending_finish.is_some() {
                continue;
            }
            if sequence.generated.is_empty()
                || sequence.filled_tokens >= sequence.prompt.len() + sequence.generated.len()
            {
                continue;
            }
            if !self.ensure_block(index, decode_at) {
                continue;
            }
            let sequence = &self.sequences[index];
            batch.push(BatchRow {
                seq: sequence.id,
                token_id: sequence.token_at(sequence.filled_tokens),
                position: sequence.filled_tokens as u32,
                slot: sequence.slot(),
            });
            decode_at.push(index);
        }
    }

    fn collect_prefill(&mut self, batch: &mut Vec<BatchRow>, decode_at: &[usize]) -> Option<usize> {
        if batch.len() >= self.limits.max_batch_tokens {
            return None;
        }
        if self.active_count() >= self.limits.max_seqs && self.prefill_index().is_none() {
            return None;
        }
        let index = if let Some(index) = self.prefill_index() {
            index
        } else {
            let index = self.waiting.pop_front()?;
            if self.active_count() >= self.limits.max_seqs {
                self.waiting.push_front(index);
                return None;
            }
            self.sequences[index].state = State::Prefill;
            index
        };
        let budget = self.limits.max_batch_tokens - batch.len();
        let chunk = self.limits.prefill_chunk.min(budget);
        let mut added = 0usize;
        let mut locked = decode_at.to_vec();
        locked.push(index);
        while added < chunk {
            let sequence = &self.sequences[index];
            if sequence.filled_tokens >= sequence.replay_len() {
                break;
            }
            if !self.ensure_block(index, &locked) {
                break;
            }
            let sequence = &self.sequences[index];
            batch.push(BatchRow {
                seq: sequence.id,
                token_id: sequence.token_at(sequence.filled_tokens),
                position: sequence.filled_tokens as u32,
                slot: sequence.slot(),
            });
            self.sequences[index].filled_tokens += 1;
            added += 1;
        }
        if added == 0 { None } else { Some(index) }
    }

    fn apply_forward(
        &mut self,
        batch: &[BatchRow],
        logits: &[Vec<f32>],
        decode_at: &[usize],
        prefill_at: Option<usize>,
    ) -> Option<usize> {
        for (row_index, &seq_index) in decode_at.iter().enumerate() {
            if let Some(row) = logits.get(row_index) {
                self.sequences[seq_index].filled_tokens += 1;
                self.sequences[seq_index].logits = Some(row.clone());
            }
        }
        let mut fresh_running = None;
        if let Some(seq_index) = prefill_at {
            let start = decode_at.len();
            let count = batch.len() - start;
            if count > 0
                && let Some(row) = logits.get(start + count - 1)
            {
                self.sequences[seq_index].logits = Some(row.clone());
            }
            let sequence = &mut self.sequences[seq_index];
            if sequence.filled_tokens >= sequence.replay_len() {
                sequence.state = State::Running;
                fresh_running = Some(seq_index);
            }
        }
        fresh_running
    }

    fn emit_ready(&mut self, fresh_running: Option<usize>) {
        for (index, sequence) in self.sequences.iter_mut().enumerate() {
            if sequence.state != State::Running || sequence.pending_finish.is_some() {
                continue;
            }
            if fresh_running == Some(index) {
                continue;
            }
            let scored = sequence.prompt.len() + sequence.generated.len();
            if sequence.filled_tokens < scored && !sequence.generated.is_empty() {
                continue;
            }
            if sequence.generated.is_empty() && sequence.filled_tokens < sequence.prompt.len() {
                continue;
            }
            let Some(logits) = sequence.logits.as_ref() else {
                continue;
            };
            let Some(id) = greedy_token(logits) else {
                sequence.pending_finish = Some("stop");
                continue;
            };
            if id == sequence.eos_id {
                sequence.pending_finish = Some("stop");
                continue;
            }
            sequence.generated.push(id);
            sequence.preempt_locked = false;
            let _ = sequence.tx.send(Event::Token(id));
            if sequence.generated.len() as u32 == sequence.max_new_tokens {
                sequence.pending_finish = Some("length");
            }
        }
    }

    fn ensure_block(&mut self, index: usize, locked: &[usize]) -> bool {
        if !self.sequences[index].needs_block() {
            return true;
        }
        if let Some(id) = self.pool.allocate() {
            self.sequences[index].block_table.push(id);
            return true;
        }
        let Some(victim) = self.victim(index, locked) else {
            return false;
        };
        self.preempt(victim);
        let Some(id) = self.pool.allocate() else {
            return false;
        };
        self.sequences[index].block_table.push(id);
        true
    }

    fn victim(&self, needy: usize, locked: &[usize]) -> Option<usize> {
        self.sequences
            .iter()
            .enumerate()
            .filter(|(index, sequence)| {
                *index != needy
                    && !locked.contains(index)
                    && matches!(sequence.state, State::Prefill | State::Running)
                    && !sequence.preempt_locked
                    && sequence.pending_finish.is_none()
            })
            .max_by_key(|(_, sequence)| sequence.id)
            .map(|(index, _)| index)
    }

    fn preempt(&mut self, index: usize) {
        let sequence = &mut self.sequences[index];
        for id in sequence.block_table.drain(..) {
            self.pool.free(id);
        }
        sequence.filled_tokens = 0;
        sequence.logits = None;
        sequence.state = State::Waiting;
        sequence.preempt_locked = true;
        self.waiting.push_front(index);
        self.preemptions += 1;
    }

    fn active_count(&self) -> usize {
        self.sequences
            .iter()
            .filter(|sequence| matches!(sequence.state, State::Prefill | State::Running))
            .count()
    }

    fn prefill_index(&self) -> Option<usize> {
        self.sequences
            .iter()
            .position(|sequence| sequence.state == State::Prefill)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::Receiver;

    use super::{BatchModel, BatchRow, Event, Limits, Request, Scheduler};
    use crate::generate::ModelError;

    struct BySeq;

    impl BatchModel for BySeq {
        fn forward(&mut self, batch: &[BatchRow]) -> Result<Vec<Vec<f32>>, ModelError> {
            Ok(batch
                .iter()
                .map(|row| {
                    let winner = if row.seq == 1 { 4 } else { 5 };
                    let mut logits = vec![0.0; 8];
                    logits[winner] = 1.0;
                    logits
                })
                .collect())
        }
    }

    fn limits() -> Limits {
        Limits {
            pool_blocks: 8,
            max_seqs: 8,
            max_batch_tokens: 256,
            prefill_chunk: 128,
        }
    }

    fn request(prompt: Vec<u32>) -> Request {
        Request {
            prompt,
            max_new_tokens: 3,
            eos_id: 7,
            temperature: 0.0,
            seed: 1,
        }
    }

    fn drain(rx: &Receiver<Event>) -> (Vec<u32>, Option<&'static str>) {
        let mut tokens = Vec::new();
        let mut reason = None;
        while let Ok(event) = rx.try_recv() {
            match event {
                Event::Token(id) => tokens.push(id),
                Event::Finished { reason: done } => reason = Some(done),
            }
        }
        (tokens, reason)
    }

    #[test]
    fn two_clients_receive_tokens_of_their_own_sequence() {
        let mut scheduler = Scheduler::new(BySeq, limits()).expect("scheduler");
        let first = scheduler.submit(request(vec![1, 2]));
        let second = scheduler.submit(request(vec![3]));
        scheduler.run_until_idle();
        let (first_tokens, first_reason) = drain(&first.events);
        let (second_tokens, second_reason) = drain(&second.events);
        assert_eq!(first_tokens, vec![4, 4, 4]);
        assert_eq!(second_tokens, vec![5, 5, 5]);
        assert_eq!(first_reason, Some("length"));
        assert_eq!(second_reason, Some("length"));
    }

    struct Counting {
        calls: usize,
    }

    impl BatchModel for Counting {
        fn forward(&mut self, batch: &[BatchRow]) -> Result<Vec<Vec<f32>>, ModelError> {
            self.calls += 1;
            BySeq.forward(batch)
        }
    }

    #[test]
    fn cancel_while_waiting_returns_blocks_and_skips_forward() {
        let mut scheduler = Scheduler::new(Counting { calls: 0 }, limits()).expect("scheduler");
        let client = scheduler.submit(request(vec![1, 2]));
        client
            .cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        scheduler.tick();
        assert_eq!(scheduler.free_blocks(), 8);
        assert_eq!(scheduler.model.calls, 0);
        let (tokens, reason) = drain(&client.events);
        assert!(tokens.is_empty());
        assert_eq!(reason, None);
    }

    #[test]
    fn cancel_while_running_returns_blocks() {
        let mut scheduler = Scheduler::new(BySeq, limits()).expect("scheduler");
        let client = scheduler.submit(request(vec![1, 2]));
        scheduler.tick();
        scheduler.tick();
        assert!(scheduler.free_blocks() < 8);
        client
            .cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        scheduler.tick();
        assert_eq!(scheduler.free_blocks(), 8);
        let (_tokens, reason) = drain(&client.events);
        assert_eq!(reason, None);
    }

    #[test]
    fn a_long_prefill_does_not_stall_the_other_decode() {
        let mut scheduler = Scheduler::new(
            BySeq,
            Limits {
                pool_blocks: 128,
                max_seqs: 8,
                max_batch_tokens: 256,
                prefill_chunk: 128,
            },
        )
        .expect("scheduler");
        let decoding = scheduler.submit(Request {
            prompt: vec![3],
            max_new_tokens: 32,
            eos_id: 7,
            temperature: 0.0,
            seed: 1,
        });
        scheduler.tick();
        scheduler.tick();
        let (started, _) = drain(&decoding.events);
        assert_eq!(started, vec![4]);
        let long = scheduler.submit(Request {
            prompt: vec![1; 1000],
            max_new_tokens: 1,
            eos_id: 7,
            temperature: 0.0,
            seed: 1,
        });
        let mut token_ticks = Vec::new();
        for tick in 0..12 {
            scheduler.tick();
            let (tokens, _) = drain(&decoding.events);
            if !tokens.is_empty() {
                token_ticks.push(tick);
            }
            let _ = drain(&long.events);
        }
        assert!(
            token_ticks.len() >= 6,
            "the decoding sequence stopped while the long prompt was prefilling: {token_ticks:?}"
        );
        for pair in token_ticks.windows(2) {
            assert!(
                pair[1] - pair[0] <= 2,
                "decode waited more than one tick past the running forward: {token_ticks:?}"
            );
        }
    }

    struct ByStep;

    impl BatchModel for ByStep {
        fn forward(&mut self, batch: &[BatchRow]) -> Result<Vec<Vec<f32>>, ModelError> {
            Ok(batch
                .iter()
                .map(|row| {
                    let winner = 1 + ((row.token_id as usize + row.position as usize) % 6);
                    let mut logits = vec![0.0; 8];
                    logits[winner] = 1.0;
                    logits
                })
                .collect())
        }
    }

    fn long_request(prompt: Vec<u32>) -> Request {
        Request {
            prompt,
            max_new_tokens: 40,
            eos_id: 7,
            temperature: 0.0,
            seed: 1,
        }
    }

    fn solo_tokens(prompt: Vec<u32>) -> Vec<u32> {
        let mut scheduler = Scheduler::new(
            ByStep,
            Limits {
                pool_blocks: 16,
                max_seqs: 8,
                max_batch_tokens: 256,
                prefill_chunk: 128,
            },
        )
        .expect("scheduler");
        let client = scheduler.submit(long_request(prompt));
        let mut tokens = Vec::new();
        for _ in 0..10_000 {
            if scheduler.idle_for_test() {
                break;
            }
            scheduler.tick();
            tokens.extend(drain(&client.events).0);
        }
        tokens
    }

    #[test]
    fn preemption_keeps_the_victim_tokens_of_a_solo_run() {
        let first_prompt = vec![1, 2, 3];
        let second_prompt = vec![2, 3, 4];
        let first_solo = solo_tokens(first_prompt.clone());
        let second_solo = solo_tokens(second_prompt.clone());
        let mut scheduler = Scheduler::new(
            ByStep,
            Limits {
                pool_blocks: 4,
                max_seqs: 8,
                max_batch_tokens: 256,
                prefill_chunk: 128,
            },
        )
        .expect("scheduler");
        let first = scheduler.submit(long_request(first_prompt));
        let second = scheduler.submit(long_request(second_prompt));
        let mut first_tokens = Vec::new();
        let mut second_tokens = Vec::new();
        let mut finished = false;
        for _ in 0..10_000 {
            if scheduler.idle_for_test() {
                finished = true;
                break;
            }
            scheduler.tick();
            first_tokens.extend(drain(&first.events).0);
            second_tokens.extend(drain(&second.events).0);
        }
        assert!(finished, "the preempting run did not finish");
        assert!(
            scheduler.preemptions() > 0,
            "a pool of 4 blocks did not preempt"
        );
        assert_eq!(first_tokens, first_solo);
        assert_eq!(second_tokens, second_solo);
        assert_eq!(scheduler.free_blocks(), 4);
    }
}
