use std::io;
use std::net::{IpAddr, SocketAddr, TcpListener};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::http::header::{AUTHORIZATION, CONTENT_LENGTH, CONTENT_TYPE};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use tokio::sync::Notify;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;

use crate::chat::{RejectedChat, accept_chat};
use crate::complete::{CompleteError, Completion, Loaded, prompt_ids};
use crate::metrics::Metrics;
use crate::scheduler::{BatchModel, Client, Event, Hub, Limits, Request as SchedRequest};

use crate::load::StartupError;

#[derive(Serialize)]
struct HealthBody {
    status: &'static str,
}

async fn health() -> Json<HealthBody> {
    Json(HealthBody { status: "ok" })
}

async fn metrics(State(state): State<AppState>) -> impl IntoResponse {
    (
        [(CONTENT_TYPE, "text/plain; version=0.0.4")],
        state.metrics.render(),
    )
}

/// Routes that exist only after the model has loaded.
pub fn health_router() -> Router {
    serve_router("")
}

#[derive(Clone)]
struct AppState {
    model_name: String,
    engine: Option<Arc<Engine>>,
    api_key: Option<String>,
    max_body_bytes: usize,
    gate: Arc<Gate>,
    ids: Arc<AtomicU64>,
    metrics: Arc<Metrics>,
}

struct Engine {
    loaded: Loaded,
    hub: Hub,
    metrics: Arc<Metrics>,
}

struct Gate {
    capacity: usize,
    max_seqs: usize,
    inner: Mutex<GateInner>,
    notify: Notify,
}

struct GateInner {
    running: usize,
    waiting: usize,
}

struct Running {
    gate: Arc<Gate>,
}

impl Drop for Running {
    fn drop(&mut self) {
        let mut gate = self.gate.inner.lock().expect("admission lock");
        gate.running = gate.running.saturating_sub(1);
        self.gate.notify.notify_one();
    }
}

impl Gate {
    fn new(capacity: usize, max_seqs: usize) -> Self {
        Self {
            capacity,
            max_seqs,
            inner: Mutex::new(GateInner {
                running: 0,
                waiting: 0,
            }),
            notify: Notify::new(),
        }
    }

    async fn enter(self: &Arc<Self>) -> Result<Running, ()> {
        loop {
            {
                let mut gate = self.inner.lock().expect("admission lock");
                if gate.running < self.max_seqs {
                    gate.running += 1;
                    return Ok(Running {
                        gate: Arc::clone(self),
                    });
                }
                if gate.waiting >= self.capacity {
                    return Err(());
                }
                gate.waiting += 1;
            }
            let mut waiting = Waiting {
                gate: Arc::clone(self),
                active: true,
            };
            self.notify.notified().await;
            waiting.active = false;
            let mut gate = self.inner.lock().expect("admission lock");
            gate.waiting = gate.waiting.saturating_sub(1);
        }
    }
}

struct Waiting {
    gate: Arc<Gate>,
    active: bool,
}

impl Drop for Waiting {
    fn drop(&mut self) {
        if self.active {
            let mut gate = self.gate.inner.lock().expect("admission lock");
            gate.waiting = gate.waiting.saturating_sub(1);
        }
    }
}

#[derive(Serialize)]
struct ModelList {
    object: &'static str,
    data: Vec<ModelItem>,
}

#[derive(Serialize)]
struct ModelItem {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: ApiError,
}

#[derive(Serialize)]
struct ApiError {
    message: &'static str,
    #[serde(rename = "type")]
    error_type: &'static str,
    code: &'static str,
}

fn api_error(
    status: StatusCode,
    message: &'static str,
    error_type: &'static str,
    code: &'static str,
) -> (StatusCode, Json<ErrorResponse>) {
    (
        status,
        Json(ErrorResponse {
            error: ApiError {
                message,
                error_type,
                code,
            },
        }),
    )
}

async fn method_not_allowed() -> (StatusCode, Json<ErrorResponse>) {
    api_error(
        StatusCode::METHOD_NOT_ALLOWED,
        "method not allowed",
        "invalid_request_error",
        "method_not_allowed",
    )
}

async fn chat(State(state): State<AppState>, request: Request) -> Response {
    if let Some(key) = &state.api_key {
        let expected = format!("Bearer {key}");
        let header = request
            .headers()
            .get(AUTHORIZATION)
            .and_then(|value| value.to_str().ok());
        if header != Some(expected.as_str()) {
            return rejected(RejectedChat {
                status: 401,
                message: "the api key is invalid",
                code: "invalid_api_key",
            });
        }
    }
    let content_type = request
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    if !content_type.starts_with("application/json") {
        return rejected(RejectedChat {
            status: 400,
            message: "content type must be application/json",
            code: "bad_request",
        });
    }
    if request
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<usize>().ok())
        .is_some_and(|length| length > state.max_body_bytes)
    {
        return too_large();
    }
    let bytes = match to_bytes(request.into_body(), state.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err(_) => return too_large(),
    };
    let body: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(body) => body,
        Err(_) => {
            return rejected(RejectedChat {
                status: 400,
                message: "the request body is invalid",
                code: "bad_request",
            });
        }
    };
    let chat = match accept_chat(&body, &state.model_name) {
        Ok(chat) => chat,
        Err(error) => return rejected(error),
    };
    let Some(engine) = state.engine.clone() else {
        return rejected(RejectedChat {
            status: 500,
            message: "the completion is not available",
            code: "internal",
        });
    };
    let (prompt, prompt_tokens) = match prompt_ids(&engine.loaded, &chat) {
        Ok(prepared) => prepared,
        Err(error) => return completion_error(error),
    };
    let queued_at = Instant::now();
    let running = match state.gate.enter().await {
        Ok(running) => running,
        Err(()) => {
            state
                .metrics
                .requests_rejected
                .fetch_add(1, Ordering::Relaxed);
            return rejected(RejectedChat {
                status: 503,
                message: "the queue is full",
                code: "queue_full",
            });
        }
    };
    let stream = chat.stream;
    let id = format!("chatcmpl-{}", state.ids.fetch_add(1, Ordering::Relaxed));
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let room = engine.loaded.working_context.saturating_sub(prompt_tokens);
    let max_new = chat.max_tokens.min(room);
    if max_new == 0 {
        drop(running);
        state.metrics.finish("length", prompt_tokens, 0);
        state
            .metrics
            .observe_ttft(queued_at.elapsed().as_secs_f64());
        return Json(completion_body(
            &id,
            created,
            &state.model_name,
            &Completion {
                pieces: Vec::new(),
                finish_reason: "length",
                prompt_tokens,
                completion_tokens: 0,
            },
        ))
        .into_response();
    }
    let submit_engine = Arc::clone(&engine);
    let request = SchedRequest {
        prompt,
        max_new_tokens: max_new,
        eos_id: engine.loaded.eos_id,
        temperature: chat.temperature,
        top_p: chat.top_p,
        top_k: chat.top_k,
        frequency_penalty: chat.frequency_penalty,
        presence_penalty: chat.presence_penalty,
        stop: chat.stop.clone(),
        seed: chat.seed.unwrap_or_else(os_seed),
    };
    let Some(client) = tokio::task::spawn_blocking(move || submit_engine.hub.submit(request))
        .await
        .ok()
        .flatten()
    else {
        drop(running);
        return rejected(RejectedChat {
            status: 500,
            message: "generation failed",
            code: "internal",
        });
    };
    let cancelled = Arc::clone(&client.cancel);
    let cancel_on_drop = CancelOnDrop(Arc::clone(&cancelled));
    if stream {
        return live_chat(
            StreamHead {
                id,
                created,
                model: state.model_name.clone(),
                queued_at,
            },
            engine,
            client,
            running,
            cancelled,
            cancel_on_drop,
        )
        .await;
    }
    let metrics = Arc::clone(&state.metrics);
    let scored = tokio::task::spawn_blocking(move || {
        let _engine = engine;
        let result = collect_client(&client);
        drop(running);
        result
    })
    .await;
    cancel_on_drop.defuse();
    let completion = match scored {
        Ok(Ok(completion)) => completion,
        Ok(Err(error)) => return completion_error(error),
        Err(_) => {
            return rejected(RejectedChat {
                status: 500,
                message: "generation failed",
                code: "internal",
            });
        }
    };
    metrics.finish(
        completion.finish_reason,
        completion.prompt_tokens,
        completion.completion_tokens,
    );
    metrics.observe_ttft(queued_at.elapsed().as_secs_f64());
    Json(completion_body(
        &id,
        created,
        &state.model_name,
        &completion,
    ))
    .into_response()
}

enum StreamMsg {
    Piece(String),
    End(Completion),
    Fail(CompleteError),
}

struct StreamHead {
    id: String,
    created: u64,
    model: String,
    queued_at: Instant,
}

async fn live_chat(
    head: StreamHead,
    engine: Arc<Engine>,
    client: Client,
    running: Running,
    cancelled: Arc<AtomicBool>,
    cancel_on_drop: CancelOnDrop,
) -> Response {
    let queued_at = head.queued_at;
    let (tx, mut rx) = mpsc::channel::<StreamMsg>(32);
    let emit_cancel = Arc::clone(&cancelled);
    let metrics = Arc::clone(&engine.metrics);
    tokio::task::spawn_blocking(move || {
        let _engine = engine;
        let mut pieces = Vec::new();
        let mut end = None;
        let mut first_piece = None;
        let mut last_piece = None;
        loop {
            match client.events.recv() {
                Ok(Event::Piece(piece)) => {
                    let now = Instant::now();
                    if first_piece.is_none() {
                        first_piece = Some(now);
                        metrics.observe_ttft(queued_at.elapsed().as_secs_f64());
                    } else if let Some(previous) = last_piece {
                        metrics.observe_tpot(now.duration_since(previous).as_secs_f64());
                    }
                    last_piece = Some(now);
                    pieces.push(piece.clone());
                    if !send_stream(&tx, StreamMsg::Piece(piece), &emit_cancel) {
                        break;
                    }
                }
                Ok(Event::Token(_)) => {}
                Ok(Event::Finished {
                    reason,
                    prompt_tokens,
                    completion_tokens,
                }) => {
                    if first_piece.is_none() {
                        metrics.observe_ttft(queued_at.elapsed().as_secs_f64());
                    }
                    metrics.finish(reason, prompt_tokens, completion_tokens);
                    end = Some(Completion {
                        pieces,
                        finish_reason: reason,
                        prompt_tokens,
                        completion_tokens,
                    });
                    break;
                }
                Err(_) => break,
            }
        }
        drop(running);
        if let Some(completion) = end {
            let _ = tx.blocking_send(StreamMsg::End(completion));
        } else {
            emit_cancel.store(true, Ordering::Relaxed);
            metrics.requests_cancel.fetch_add(1, Ordering::Relaxed);
            metrics.disconnects.fetch_add(1, Ordering::Relaxed);
            let _ = tx.blocking_send(StreamMsg::Fail(CompleteError::Generate));
        }
    });
    match rx.recv().await {
        Some(StreamMsg::Piece(piece)) => {
            live_stream_response(head, Some(piece), rx, cancelled, cancel_on_drop)
        }
        Some(StreamMsg::End(completion)) => {
            cancel_on_drop.defuse();
            stream_response(&head.id, head.created, &head.model, &completion)
        }
        Some(StreamMsg::Fail(error)) => {
            cancel_on_drop.defuse();
            completion_error(error)
        }
        None => {
            cancel_on_drop.defuse();
            rejected(RejectedChat {
                status: 500,
                message: "generation failed",
                code: "internal",
            })
        }
    }
}

fn os_seed() -> u64 {
    use rand::Rng;
    rand::rng().random()
}

fn collect_client(client: &Client) -> Result<Completion, CompleteError> {
    let mut pieces = Vec::new();
    loop {
        match client.events.recv() {
            Ok(Event::Piece(piece)) => pieces.push(piece),
            Ok(Event::Token(_)) => {}
            Ok(Event::Finished {
                reason,
                prompt_tokens,
                completion_tokens,
            }) => {
                return Ok(Completion {
                    pieces,
                    finish_reason: reason,
                    prompt_tokens,
                    completion_tokens,
                });
            }
            Err(_) => return Err(CompleteError::Generate),
        }
    }
}

fn send_stream(tx: &mpsc::Sender<StreamMsg>, message: StreamMsg, cancelled: &AtomicBool) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let mut message = message;
    loop {
        match tx.try_send(message) {
            Ok(()) => return true,
            Err(mpsc::error::TrySendError::Closed(_)) => {
                cancelled.store(true, Ordering::Relaxed);
                return false;
            }
            Err(mpsc::error::TrySendError::Full(returned)) => {
                if std::time::Instant::now() >= deadline {
                    cancelled.store(true, Ordering::Relaxed);
                    return false;
                }
                message = returned;
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
}

fn live_stream_response(
    head: StreamHead,
    first: Option<String>,
    mut pieces: mpsc::Receiver<StreamMsg>,
    cancelled: Arc<AtomicBool>,
    cancel_on_drop: CancelOnDrop,
) -> Response {
    let (tx, rx) = mpsc::channel::<String>(32);
    tokio::spawn(async move {
        let _cancel = cancel_on_drop;
        let mut index = 0usize;
        if let Some(piece) = first {
            if tx
                .send(sse_piece(
                    &head.id,
                    head.created,
                    &head.model,
                    index,
                    &piece,
                ))
                .await
                .is_err()
            {
                cancelled.store(true, Ordering::Relaxed);
                return;
            }
            index += 1;
        }
        while let Some(message) = pieces.recv().await {
            match message {
                StreamMsg::Piece(piece) => {
                    if tx
                        .send(sse_piece(
                            &head.id,
                            head.created,
                            &head.model,
                            index,
                            &piece,
                        ))
                        .await
                        .is_err()
                    {
                        cancelled.store(true, Ordering::Relaxed);
                        return;
                    }
                    index += 1;
                }
                StreamMsg::End(completion) => {
                    let _ = tx
                        .send(sse_end(
                            &head.id,
                            head.created,
                            &head.model,
                            &completion,
                            index == 0,
                        ))
                        .await;
                    let _ = tx.send("data: [DONE]\n\n".to_string()).await;
                    return;
                }
                StreamMsg::Fail(_) => return,
            }
        }
    });
    let stream = ReceiverStream::new(rx).map(Ok::<String, std::convert::Infallible>);
    (
        [(CONTENT_TYPE, "text/event-stream")],
        Body::from_stream(stream),
    )
        .into_response()
}

struct CancelOnDrop(Arc<AtomicBool>);

impl CancelOnDrop {
    fn defuse(self) {
        std::mem::forget(self);
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn rejected(error: RejectedChat) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::BAD_REQUEST);
    let error_type = if error.status == 401 {
        "authentication_error"
    } else if error.status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        status,
        Json(error_body(error.message, error_type, error.code)),
    )
        .into_response()
}

fn too_large() -> Response {
    rejected(RejectedChat {
        status: 413,
        message: "the request body is too large",
        code: "body_too_large",
    })
}

fn completion_error(error: CompleteError) -> Response {
    match error {
        CompleteError::ContextLength => rejected(RejectedChat {
            status: 400,
            message: "the prompt is longer than the working context",
            code: "context_length_exceeded",
        }),
        CompleteError::Tokenize => rejected(RejectedChat {
            status: 400,
            message: "the prompt cannot be tokenized",
            code: "bad_request",
        }),
        CompleteError::Template => rejected(RejectedChat {
            status: 500,
            message: "the chat template failed",
            code: "internal",
        }),
        CompleteError::Cancelled => rejected(RejectedChat {
            status: 500,
            message: "the request was cancelled",
            code: "internal",
        }),
        CompleteError::Generate => rejected(RejectedChat {
            status: 500,
            message: "generation failed",
            code: "internal",
        }),
    }
}

#[derive(Serialize)]
struct ChatCompletion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<Choice>,
    usage: UsageBody,
}

#[derive(Serialize)]
struct Choice {
    index: u32,
    message: AssistantMessage,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct AssistantMessage {
    role: &'static str,
    content: String,
}

#[derive(Serialize)]
struct UsageBody {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[derive(Serialize)]
struct Chunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<UsageBody>,
}

#[derive(Serialize)]
struct ChunkChoice {
    index: u32,
    delta: Delta,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

fn completion_body(id: &str, created: u64, model: &str, completion: &Completion) -> ChatCompletion {
    ChatCompletion {
        id: id.to_string(),
        object: "chat.completion",
        created,
        model: model.to_string(),
        choices: vec![Choice {
            index: 0,
            message: AssistantMessage {
                role: "assistant",
                content: completion.text(),
            },
            finish_reason: completion.finish_reason,
        }],
        usage: usage_body(completion),
    }
}

fn sse_piece(id: &str, created: u64, model: &str, index: usize, piece: &str) -> String {
    let mut body = String::from("data: ");
    body.push_str(
        &serde_json::to_string(&chunk(
            id,
            created,
            model,
            Delta {
                role: (index == 0).then_some("assistant"),
                content: Some(piece.to_string()),
            },
            None,
            None,
        ))
        .expect("chunk"),
    );
    body.push_str("\n\n");
    body
}

fn sse_end(id: &str, created: u64, model: &str, completion: &Completion, role: bool) -> String {
    let mut body = String::from("data: ");
    body.push_str(
        &serde_json::to_string(&chunk(
            id,
            created,
            model,
            Delta {
                role: role.then_some("assistant"),
                content: None,
            },
            Some(completion.finish_reason),
            Some(usage_body(completion)),
        ))
        .expect("chunk"),
    );
    body.push_str("\n\n");
    body
}

fn stream_response(id: &str, created: u64, model: &str, completion: &Completion) -> Response {
    let mut body = String::new();
    for (index, piece) in completion.pieces.iter().enumerate() {
        body.push_str("data: ");
        body.push_str(
            &serde_json::to_string(&chunk(
                id,
                created,
                model,
                Delta {
                    role: (index == 0).then_some("assistant"),
                    content: Some(piece.clone()),
                },
                None,
                None,
            ))
            .expect("chunk"),
        );
        body.push_str("\n\n");
    }
    body.push_str("data: ");
    body.push_str(
        &serde_json::to_string(&chunk(
            id,
            created,
            model,
            Delta {
                role: completion.pieces.is_empty().then_some("assistant"),
                content: None,
            },
            Some(completion.finish_reason),
            Some(usage_body(completion)),
        ))
        .expect("chunk"),
    );
    body.push_str("\n\ndata: [DONE]\n\n");
    ([(CONTENT_TYPE, "text/event-stream")], body).into_response()
}

fn chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Delta,
    finish_reason: Option<&'static str>,
    usage: Option<UsageBody>,
) -> Chunk {
    Chunk {
        id: id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta,
            finish_reason,
        }],
        usage,
    }
}

fn usage_body(completion: &Completion) -> UsageBody {
    UsageBody {
        prompt_tokens: completion.prompt_tokens,
        completion_tokens: completion.completion_tokens,
        total_tokens: completion
            .prompt_tokens
            .saturating_add(completion.completion_tokens),
    }
}

fn error_body(
    message: &'static str,
    error_type: &'static str,
    code: &'static str,
) -> ErrorResponse {
    ErrorResponse {
        error: ApiError {
            message,
            error_type,
            code,
        },
    }
}

async fn list_models(State(state): State<AppState>) -> Json<ModelList> {
    Json(ModelList {
        object: "list",
        data: vec![ModelItem {
            id: state.model_name,
            object: "model",
            owned_by: "local",
        }],
    })
}

/// The loaded model is the only entry `GET /v1/models` may return.
fn routes(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health).fallback(method_not_allowed))
        .route("/metrics", get(metrics).fallback(method_not_allowed))
        .route("/v1/models", get(list_models).fallback(method_not_allowed))
        .route(
            "/v1/chat/completions",
            post(chat).fallback(method_not_allowed),
        )
        .with_state(state)
}

/// Routes for a loaded name before a model is attached. A valid chat is not scored.
pub fn serve_router(model_name: &str) -> Router {
    routes(named_state(model_name, None, None, 1024 * 1024, 64, 1))
}

/// Limits that `serve` applies after the model has loaded.
pub struct AttachLimits {
    pub api_key: Option<String>,
    pub max_body_bytes: usize,
    pub queue_capacity: usize,
    pub pool_blocks: usize,
    pub max_seqs: usize,
    pub max_batch_tokens: usize,
    pub prefill_chunk: usize,
}

/// Routes that score `model` with the configured scheduler limits.
pub fn serve_attached(
    model_name: &str,
    loaded: Loaded,
    model: Box<dyn BatchModel + Send>,
    limits: AttachLimits,
) -> Router {
    routes(named_state(
        model_name,
        attach_engine(
            loaded,
            model,
            limits.max_seqs,
            limits.pool_blocks,
            limits.max_batch_tokens,
            limits.prefill_chunk,
        )
        .map(Arc::new),
        limits.api_key,
        limits.max_body_bytes,
        limits.queue_capacity,
        limits.max_seqs,
    ))
}

fn attach_engine(
    loaded: Loaded,
    model: Box<dyn BatchModel + Send>,
    max_seqs: usize,
    pool_blocks: usize,
    max_batch_tokens: usize,
    prefill_chunk: usize,
) -> Option<Engine> {
    let vocab = loaded.vocab.clone();
    let metrics = Arc::new(Metrics::new());
    let hub = Hub::start(
        model,
        Limits {
            pool_blocks,
            max_seqs,
            max_batch_tokens,
            prefill_chunk,
        },
        vocab,
        Arc::clone(&metrics),
    )?;
    metrics.up.store(1, std::sync::atomic::Ordering::Relaxed);
    metrics
        .kv_blocks
        .store(pool_blocks as u64, std::sync::atomic::Ordering::Relaxed);
    metrics
        .kv_blocks_free
        .store(pool_blocks as u64, std::sync::atomic::Ordering::Relaxed);
    Some(Engine {
        loaded,
        hub,
        metrics,
    })
}

fn named_state(
    model_name: &str,
    engine: Option<Arc<Engine>>,
    api_key: Option<String>,
    max_body_bytes: usize,
    queue_capacity: usize,
    max_seqs: usize,
) -> AppState {
    let metrics = engine
        .as_ref()
        .map(|engine| Arc::clone(&engine.metrics))
        .unwrap_or_else(|| Arc::new(Metrics::new()));
    AppState {
        model_name: model_name.to_string(),
        engine,
        api_key,
        max_body_bytes,
        gate: Arc::new(Gate::new(queue_capacity, max_seqs)),
        ids: Arc::new(AtomicU64::new(1)),
        metrics,
    }
}

/// Open `addr` on the process. An occupied port is distinct from any other bind failure.
pub fn bind_listener(addr: SocketAddr) -> Result<TcpListener, StartupError> {
    TcpListener::bind(addr).map_err(|error| classify_bind_error(addr, error))
}

pub(crate) fn classify_bind_error(addr: SocketAddr, error: io::Error) -> StartupError {
    if error.kind() == io::ErrorKind::AddrInUse {
        StartupError::PortInUse { port: addr.port() }
    } else {
        StartupError::Bind {
            address: addr.to_string(),
        }
    }
}

/// Turn a host string and a port into the address `serve` will bind.
pub fn serve_addr(host: &str, port: u16) -> Result<SocketAddr, StartupError> {
    let ip: IpAddr = host.parse().map_err(|_| StartupError::Bind {
        address: format!("{host}:{port}"),
    })?;
    Ok(SocketAddr::new(ip, port))
}

#[cfg(test)]
mod tests {
    use super::{
        AttachLimits, Loaded, attach_engine, bind_listener, health_router, named_state, routes,
        serve_addr, serve_attached, serve_router,
    };
    use crate::generate::ModelError;
    use crate::load::StartupError;
    use crate::scheduler::{BatchModel, BatchRow};
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    use tower::util::ServiceExt;

    #[tokio::test]
    async fn get_metrics_returns_prometheus_text() {
        let response = serve_router("tiny")
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("infer_up"));
        assert!(text.contains("infer_queue_waiting"));
        assert!(text.contains("infer_kv_blocks"));
    }

    #[tokio::test]
    async fn get_health_is_ok() {
        let response = health_router()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(bytes.as_ref(), br#"{"status":"ok"}"#);
    }

    #[tokio::test]
    async fn get_models_lists_the_loaded_name() {
        for name in ["tiny", "other name"] {
            let response = serve_router(name)
                .oneshot(
                    Request::builder()
                        .uri("/v1/models")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), 200);
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let expected = format!(
                r#"{{"object":"list","data":[{{"id":"{name}","object":"model","owned_by":"local"}}]}}"#
            );
            assert_eq!(bytes.as_ref(), expected.as_bytes());
        }
    }

    #[tokio::test]
    async fn empty_messages_are_a_bad_request() {
        let response = serve_router("tiny")
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model":"tiny","messages":[]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 400);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            bytes.as_ref(),
            br#"{"error":{"message":"messages must not be empty","type":"invalid_request_error","code":"bad_request"}}"#
        );
    }

    #[tokio::test]
    async fn an_unknown_role_is_a_bad_request() {
        for body in [
            r#"{"model":"tiny","messages":[{"role":"tool","content":"hi"}]}"#,
            r#"{"model":"tiny","messages":[{"role":"user","content":"hi"},{"role":"tool","content":"x"}]}"#,
        ] {
            let response = serve_router("tiny")
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), 400, "{body}");
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(
                bytes.as_ref(),
                br#"{"error":{"message":"the message role is unknown","type":"invalid_request_error","code":"bad_request"}}"#,
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn a_non_string_content_is_a_bad_request() {
        for body in [
            r#"{"model":"tiny","messages":[{"role":"user","content":1}]}"#,
            r#"{"model":"tiny","messages":[{"role":"user","content":null}]}"#,
            r#"{"model":"tiny","messages":[{"role":"user","content":["hi"]}]}"#,
            r#"{"model":"tiny","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":{"text":"x"}}]}"#,
        ] {
            let response = serve_router("tiny")
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), 400, "{body}");
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(
                bytes.as_ref(),
                br#"{"error":{"message":"message content must be a string","type":"invalid_request_error","code":"bad_request"}}"#,
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn a_different_model_name_is_not_found() {
        let response = serve_router("tiny")
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"other","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 404);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            bytes.as_ref(),
            br#"{"error":{"message":"the model was not found","type":"invalid_request_error","code":"model_not_found"}}"#
        );
    }

    #[tokio::test]
    async fn a_known_role_is_not_rejected() {
        for (role, content) in [("system", "hi"), ("user", "hi"), ("assistant", "")] {
            let body = format!(
                r#"{{"model":"tiny","messages":[{{"role":"{role}","content":"{content}"}}]}}"#
            );
            let response = serve_router("tiny")
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), 500, "{role}");
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(
                bytes.as_ref(),
                br#"{"error":{"message":"the completion is not available","type":"server_error","code":"internal"}}"#,
                "{role}"
            );
        }
    }

    #[tokio::test]
    async fn a_wrong_method_on_a_known_path_is_method_not_allowed() {
        for (method, uri) in [
            ("POST", "/health"),
            ("POST", "/v1/models"),
            ("GET", "/v1/chat/completions"),
        ] {
            let response = serve_router("tiny")
                .oneshot(
                    Request::builder()
                        .method(method)
                        .uri(uri)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), 405, "{method} {uri}");
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(
                bytes.as_ref(),
                br#"{"error":{"message":"method not allowed","type":"invalid_request_error","code":"method_not_allowed"}}"#,
                "{uri}"
            );
        }
    }

    #[tokio::test]
    async fn an_unknown_path_is_not_method_not_allowed() {
        let response = serve_router("tiny")
            .oneshot(
                Request::builder()
                    .uri("/missing")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 404);
    }

    #[tokio::test]
    async fn get_health_over_the_socket() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let std_listener = bind_listener("127.0.0.1:0".parse().unwrap()).unwrap();
        let port = std_listener.local_addr().unwrap().port();
        std_listener.set_nonblocking(true).unwrap();
        let listener = tokio::net::TcpListener::from_std(std_listener).unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, health_router()).await;
        });
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut buffer = Vec::new();
        stream.read_to_end(&mut buffer).await.unwrap();
        let text = String::from_utf8(buffer).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 "));
        assert!(text.contains("\r\n\r\n{\"status\":\"ok\"}"));
    }

    #[test]
    fn binding_a_taken_port_names_the_port() {
        let first = bind_listener("127.0.0.1:0".parse().unwrap()).unwrap();
        let port = first.local_addr().unwrap().port();
        let error = bind_listener(([127, 0, 0, 1], port).into()).unwrap_err();
        assert_eq!(error, StartupError::PortInUse { port });
        assert_eq!(error.to_string(), format!("the port {port} is in use"));
    }

    #[test]
    fn a_host_that_is_not_an_address_is_not_in_use() {
        let error = serve_addr("not-a-host", 8080).unwrap_err();
        assert_eq!(
            error,
            StartupError::Bind {
                address: "not-a-host:8080".to_string(),
            }
        );
        assert_eq!(error.to_string(), "failed to bind not-a-host:8080");
    }

    #[derive(Clone)]
    struct Hold {
        entered: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
    }

    struct Script {
        rows: Vec<Vec<f32>>,
        cursor: usize,
        hold: Option<Hold>,
        hold_from: usize,
    }

    impl BatchModel for Script {
        fn forward(&mut self, batch: &[BatchRow]) -> Result<Vec<Vec<f32>>, ModelError> {
            if let Some(hold) = &self.hold
                && self.cursor >= self.hold_from
            {
                hold.entered.store(true, Ordering::Relaxed);
                while !hold.release.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            let row = self.rows[self.cursor].clone();
            self.cursor += 1;
            Ok(batch.iter().map(|_| row.clone()).collect())
        }
    }

    fn hold_pair() -> Hold {
        Hold {
            entered: Arc::new(AtomicBool::new(false)),
            release: Arc::new(AtomicBool::new(false)),
        }
    }

    async fn wait_until_entered(hold: &Hold) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !hold.entered.load(Ordering::Relaxed) {
            assert!(Instant::now() < deadline, "the model did not start");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    fn chat_vocab() -> Vec<String> {
        [
            "<|im_start|>",
            "user",
            "\n",
            "hi",
            "<|im_end|>",
            "assistant",
            "yo",
            "</s>",
        ]
        .into_iter()
        .map(str::to_string)
        .collect()
    }

    fn yo_rows() -> Vec<Vec<f32>> {
        let mut reply = vec![0.0; 8];
        reply[6] = 1.0;
        let mut eos = vec![0.0; 8];
        eos[7] = 1.0;
        vec![reply, eos]
    }

    fn scored(
        context: u32,
        queue: usize,
        key: Option<&str>,
        body_limit: usize,
        model: Script,
    ) -> axum::Router {
        let engine = attach_engine(
            Loaded {
                vocab: chat_vocab(),
                eos_id: 7,
                add_bos: false,
                bos_id: 0,
                working_context: context,
                template: None,
            },
            Box::new(model),
            1,
            256,
            256,
            128,
        )
        .expect("engine");
        routes(named_state(
            "tiny",
            Some(Arc::new(engine)),
            key.map(str::to_string),
            body_limit,
            queue,
            1,
        ))
    }

    fn metric_value(text: &str, name: &str) -> u64 {
        text.lines()
            .find_map(|line| line.strip_prefix(&format!("{name} ")))
            .and_then(|value| value.parse().ok())
            .unwrap_or(0)
    }

    fn chat_request(body: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn metrics_record_tokens_and_ttft_after_one_chat() {
        let app = scored(
            64,
            64,
            None,
            1024 * 1024,
            Script {
                rows: yo_rows(),
                cursor: 0,
                hold: None,
                hold_from: 0,
            },
        );
        let chat = app
            .clone()
            .oneshot(chat_request(
                r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0}"#,
            ))
            .await
            .unwrap();
        assert_eq!(chat.status(), 200);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let text = String::from_utf8(
            response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains("infer_up 1"), "{text}");
        assert!(
            metric_value(&text, "infer_tokens_generated_total") > 0,
            "{text}"
        );
        assert!(
            metric_value(&text, "infer_ttft_seconds_count") > 0,
            "{text}"
        );
    }

    #[tokio::test]
    async fn a_greedy_chat_returns_one_completion() {
        let app = scored(
            64,
            64,
            None,
            1024 * 1024,
            Script {
                rows: yo_rows(),
                cursor: 0,
                hold: None,
                hold_from: 0,
            },
        );
        let response = app
            .oneshot(chat_request(
                r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0}"#,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["model"], "tiny");
        assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
        assert_eq!(body["choices"][0]["message"]["content"], "yo");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["prompt_tokens"], 9);
        assert_eq!(body["usage"]["completion_tokens"], 1);
        assert_eq!(body["usage"]["total_tokens"], 10);
    }

    #[tokio::test]
    async fn a_stream_ends_with_done() {
        let app = scored(
            64,
            64,
            None,
            1024 * 1024,
            Script {
                rows: yo_rows(),
                cursor: 0,
                hold: None,
                hold_from: 0,
            },
        );
        let response = app
            .oneshot(chat_request(
                r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true}"#,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("chat.completion.chunk"));
        assert!(text.contains("yo"));
        assert!(text.contains("data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn a_prompt_past_the_context_is_400() {
        let app = scored(
            1,
            64,
            None,
            1024 * 1024,
            Script {
                rows: yo_rows(),
                cursor: 0,
                hold: None,
                hold_from: 0,
            },
        );
        let response = app
            .oneshot(chat_request(
                r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), 400);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            bytes.as_ref(),
            br#"{"error":{"message":"the prompt is longer than the working context","type":"invalid_request_error","code":"context_length_exceeded"}}"#
        );
    }

    #[tokio::test]
    async fn a_missing_api_key_is_rejected_and_health_stays_open() {
        let app = scored(
            64,
            64,
            Some("secret"),
            1024 * 1024,
            Script {
                rows: yo_rows(),
                cursor: 0,
                hold: None,
                hold_from: 0,
            },
        );
        let missing = app
            .clone()
            .oneshot(chat_request(
                r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .await
            .unwrap();
        assert_eq!(missing.status(), 401);
        let bytes = missing.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            bytes.as_ref(),
            br#"{"error":{"message":"the api key is invalid","type":"authentication_error","code":"invalid_api_key"}}"#
        );
        let mut authed = chat_request(
            r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0}"#,
        );
        authed
            .headers_mut()
            .insert("authorization", "Bearer secret".parse().unwrap());
        let ok = app.clone().oneshot(authed).await.unwrap();
        assert_eq!(ok.status(), 200);
        let health = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), 200);
    }

    #[tokio::test]
    async fn a_body_over_the_limit_is_413() {
        let app = scored(
            64,
            64,
            None,
            8,
            Script {
                rows: yo_rows(),
                cursor: 0,
                hold: None,
                hold_from: 0,
            },
        );
        let request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("content-length", "64")
            .body(Body::from(r#"{"model":"tiny","messages":[]}"#))
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), 413);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            bytes.as_ref(),
            br#"{"error":{"message":"the request body is too large","type":"invalid_request_error","code":"body_too_large"}}"#
        );
    }

    #[tokio::test]
    async fn a_full_queue_is_503_while_health_stays_up() {
        let hold = hold_pair();
        let app = scored(
            64,
            0,
            None,
            1024 * 1024,
            Script {
                rows: yo_rows(),
                cursor: 0,
                hold: Some(hold.clone()),
                hold_from: 0,
            },
        );
        let first = app.clone();
        let running = tokio::spawn(async move {
            first
                .oneshot(chat_request(
                    r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0}"#,
                ))
                .await
                .unwrap()
        });
        wait_until_entered(&hold).await;
        let full = app
            .clone()
            .oneshot(chat_request(
                r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .await
            .unwrap();
        assert_eq!(full.status(), 503);
        let bytes = full.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            bytes.as_ref(),
            br#"{"error":{"message":"the queue is full","type":"server_error","code":"queue_full"}}"#
        );
        let health = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), 200);
        hold.release.store(true, Ordering::Relaxed);
        assert_eq!(running.await.unwrap().status(), 200);
    }

    #[tokio::test]
    async fn a_dropped_chat_leaves_health_ok() {
        let hold = hold_pair();
        let app = scored(
            64,
            64,
            None,
            1024 * 1024,
            Script {
                rows: yo_rows(),
                cursor: 0,
                hold: Some(hold.clone()),
                hold_from: 0,
            },
        );
        let first = app.clone();
        let running = tokio::spawn(async move {
            first
                .oneshot(chat_request(
                    r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0}"#,
                ))
                .await
                .unwrap()
        });
        wait_until_entered(&hold).await;
        running.abort();
        let health = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), 200);
        hold.release.store(true, Ordering::Relaxed);
        let _ = running.await;
    }

    struct ReleaseOnDrop(Arc<AtomicBool>);

    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    #[tokio::test]
    async fn a_stream_yields_the_first_piece_before_the_next_forward() {
        let hold = hold_pair();
        let _release = ReleaseOnDrop(Arc::clone(&hold.release));
        let app = scored(
            64,
            64,
            None,
            1024 * 1024,
            Script {
                rows: yo_rows(),
                cursor: 0,
                hold: Some(hold.clone()),
                hold_from: 1,
            },
        );
        let response = tokio::time::timeout(
            Duration::from_secs(2),
            app.oneshot(chat_request(
                r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0,"stream":true}"#,
            )),
        )
        .await
        .expect("the stream stayed closed while the next forward was held")
        .unwrap();
        assert_eq!(response.status(), 200);
        wait_until_entered(&hold).await;
        let mut body = response.into_body();
        let mut seen = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !String::from_utf8_lossy(&seen).contains("yo") {
            assert!(Instant::now() < deadline, "the first piece stayed buffered");
            let frame = tokio::time::timeout(Duration::from_millis(200), body.frame())
                .await
                .expect("the first piece stayed buffered")
                .expect("stream ended before the first piece")
                .unwrap();
            if let Some(data) = frame.data_ref() {
                seen.extend_from_slice(data);
            }
        }
        assert!(!hold.release.load(Ordering::Relaxed));
        hold.release.store(true, Ordering::Relaxed);
        let rest = body.collect().await.unwrap().to_bytes();
        seen.extend_from_slice(&rest);
        let text = String::from_utf8(seen).unwrap();
        assert!(text.contains("data: [DONE]\n\n"));
    }

    struct BySeq {
        seen: std::sync::Mutex<Vec<u64>>,
    }

    impl crate::scheduler::BatchModel for BySeq {
        fn forward(
            &mut self,
            batch: &[crate::scheduler::BatchRow],
        ) -> Result<Vec<Vec<f32>>, ModelError> {
            self.seen
                .lock()
                .expect("seen")
                .extend(batch.iter().map(|row| row.seq));
            Ok(batch
                .iter()
                .map(|row| {
                    let winner = if row.position < 9 { 6 } else { 7 };
                    let mut logits = vec![0.0; 8];
                    logits[winner] = 1.0;
                    logits
                })
                .collect())
        }
    }

    struct HoldBySeq {
        hold: Hold,
    }

    impl BatchModel for HoldBySeq {
        fn forward(&mut self, batch: &[BatchRow]) -> Result<Vec<Vec<f32>>, ModelError> {
            self.hold.entered.store(true, Ordering::Relaxed);
            while !self.hold.release.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
            BySeq {
                seen: std::sync::Mutex::new(Vec::new()),
            }
            .forward(batch)
        }
    }

    #[tokio::test]
    async fn serve_attached_admits_a_second_chat_while_the_first_is_held() {
        let hold = hold_pair();
        let _release = ReleaseOnDrop(Arc::clone(&hold.release));
        let app = serve_attached(
            "tiny",
            Loaded {
                vocab: chat_vocab(),
                eos_id: 7,
                add_bos: false,
                bos_id: 0,
                working_context: 64,
                template: None,
            },
            Box::new(HoldBySeq { hold: hold.clone() }),
            AttachLimits {
                api_key: None,
                max_body_bytes: 1024 * 1024,
                queue_capacity: 0,
                pool_blocks: 256,
                max_seqs: 8,
                max_batch_tokens: 256,
                prefill_chunk: 128,
            },
        );
        let body =
            r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0}"#;
        let first = app.clone();
        let running = tokio::spawn(async move { first.oneshot(chat_request(body)).await.unwrap() });
        wait_until_entered(&hold).await;
        let second = app.clone();
        let waiting =
            tokio::spawn(async move { second.oneshot(chat_request(body)).await.unwrap() });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !waiting.is_finished(),
            "the second chat was rejected while the first was held"
        );
        hold.release.store(true, Ordering::Relaxed);
        assert_eq!(running.await.unwrap().status(), 200);
        assert_eq!(waiting.await.unwrap().status(), 200);
    }

    #[tokio::test]
    async fn two_chats_at_once_each_return_their_own_reply() {
        let model = BySeq {
            seen: std::sync::Mutex::new(Vec::new()),
        };
        let engine = attach_engine(
            Loaded {
                vocab: chat_vocab(),
                eos_id: 7,
                add_bos: false,
                bos_id: 0,
                working_context: 64,
                template: None,
            },
            Box::new(model),
            8,
            256,
            256,
            128,
        )
        .expect("engine");
        let app = routes(named_state(
            "tiny",
            Some(Arc::new(engine)),
            None,
            1024 * 1024,
            64,
            8,
        ));
        let body =
            r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}],"temperature":0}"#;
        let first = app.clone();
        let second = app.clone();
        let left = tokio::spawn(async move { first.oneshot(chat_request(body)).await.unwrap() });
        let right = tokio::spawn(async move { second.oneshot(chat_request(body)).await.unwrap() });
        let left = left.await.unwrap();
        let right = right.await.unwrap();
        assert_eq!(left.status(), 200);
        assert_eq!(right.status(), 200);
        let left: serde_json::Value =
            serde_json::from_slice(&left.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let right: serde_json::Value =
            serde_json::from_slice(&right.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(left["choices"][0]["message"]["content"], "yo");
        assert_eq!(right["choices"][0]["message"]["content"], "yo");
    }
}
