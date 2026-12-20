use std::ffi::OsString;

use crate::cli::{Command, GenerateCommand, ServeCommand, UsageError, parse_args, read_prompt};
use crate::encode::{DecodeError, EncodeError, decode_tokens, encode_prompt};
use crate::generate::{GenerateError, Model, greedy_continue};
use crate::http::{bind_listener, serve_addr};
use crate::kv::block_count;
use crate::llama::load_llama;
use crate::load::{ModelCard, StartupError};
use crate::paged::{PagedLlama, load_paged};
use crate::platform::{
    PoolRequest, detect_ram_mb, parse_kv_pool_mb, require_host_simd, resolve_kv_pool, startup_line,
    target_triple,
};

/// Working context when `generate` is not given `--max-context`.
const DEFAULT_MAX_CONTEXT: u32 = 4096;

/// `ingle generate` could not print a continuation.
#[derive(Debug)]
pub enum RunError {
    Usage(UsageError),
    EmptyPrompt,
    Startup(StartupError),
    Continuation(ContinuationError),
}

/// Parse `args`, load the GGUF file, and return the greedy continuation.
/// `stdin` is used only when the positional prompt is omitted.
pub fn generate_text<I, S>(
    args: I,
    infer_model: Option<&str>,
    stdin: &str,
) -> Result<String, RunError>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString> + Clone,
{
    let command = parse_args(args, infer_model).map_err(RunError::Usage)?;
    let Command::Generate(command) = command else {
        return Err(RunError::Usage(UsageError {
            message: "expected generate".to_string(),
        }));
    };
    generate_from_command(command, stdin)
}

/// Score an already parsed `generate` command. The caller reads stdin only for [`crate::cli::PromptInput::Stdin`].
pub fn generate_from_command(command: GenerateCommand, stdin: &str) -> Result<String, RunError> {
    let prompt = read_prompt(command.prompt, stdin).map_err(|_| RunError::EmptyPrompt)?;
    require_host_simd().map_err(RunError::Startup)?;
    let pool = resolve_kv_pool(PoolRequest::Auto, detect_ram_mb()).map_err(RunError::Startup)?;
    tracing::info!("{}", startup_line(target_triple(), &pool));
    let (card, mut model) =
        load_llama(&command.model, DEFAULT_MAX_CONTEXT).map_err(RunError::Startup)?;
    continuation_text(&mut model, &card, &prompt, command.max_tokens)
        .map_err(RunError::Continuation)
}

/// A loaded model and the socket that opened only after that load.
pub struct Listening {
    pub card: ModelCard,
    pub model: PagedLlama,
    pub pool_blocks: usize,
    pub listener: std::net::TcpListener,
}

/// Check the CPU, log the pool, load the GGUF file, then bind `command`.
pub fn open_serve(command: &ServeCommand) -> Result<Listening, RunError> {
    require_host_simd().map_err(RunError::Startup)?;
    check_serve_limits(command).map_err(RunError::Startup)?;
    let request = parse_kv_pool_mb(&command.kv_pool_mb).map_err(RunError::Startup)?;
    let pool = resolve_kv_pool(request, detect_ram_mb()).map_err(RunError::Startup)?;
    tracing::info!("{}", startup_line(target_triple(), &pool));
    let card = crate::load::inspect_gguf(&command.model, command.max_context)
        .map_err(RunError::Startup)?;
    let pool_bytes = u64::from(pool.mb) * 1024 * 1024;
    let blocks = block_count(
        pool_bytes,
        card.block_count,
        card.head_count_kv,
        card.head_dim,
    )
    .ok_or(RunError::Startup(StartupError::KvPoolEmpty))?;
    let (card, model) =
        load_paged(&command.model, command.max_context, blocks).map_err(RunError::Startup)?;
    let template = if card.chat_template.is_some() {
        "gguf"
    } else {
        "chatml"
    };
    tracing::info!("chat_template={template}");
    let addr = serve_addr(&command.host, command.port).map_err(RunError::Startup)?;
    let listener = bind_listener(addr).map_err(RunError::Startup)?;
    Ok(Listening {
        card,
        model,
        pool_blocks: blocks,
        listener,
    })
}

fn check_serve_limits(command: &ServeCommand) -> Result<(), StartupError> {
    if !(1..=64).contains(&command.max_seqs) {
        return Err(StartupError::MaxSeqs);
    }
    if command.prefill_chunk < 16 || command.prefill_chunk > command.max_batch_tokens {
        return Err(StartupError::PrefillChunk);
    }
    Ok(())
}

/// The prompt did not become printed text.
#[derive(Debug, PartialEq, Eq)]
pub enum ContinuationError {
    Encode(EncodeError),
    Generate(GenerateError),
    Decode(DecodeError),
}

/// Encode `prompt`, score it, and decode the new tokens. EOS is already omitted.
pub fn continuation_text<M: Model>(
    model: &mut M,
    card: &ModelCard,
    prompt: &str,
    max_new_tokens: u32,
) -> Result<String, ContinuationError> {
    let prompt_ids = encode_prompt(prompt, &card.tokens, card.add_bos, card.bos_id)
        .map_err(ContinuationError::Encode)?;
    let generated = greedy_continue(model, &prompt_ids, max_new_tokens, card.eos_id)
        .map_err(ContinuationError::Generate)?;
    decode_tokens(&generated.tokens, &card.tokens).map_err(ContinuationError::Decode)
}

#[cfg(test)]
mod tests {
    use super::{ContinuationError, RunError, continuation_text, generate_text, open_serve};
    use crate::generate::{Model, ModelError, TokenRow};
    use crate::load::{ModelCard, StartupError};

    struct Script {
        rows: Vec<Vec<f32>>,
        cursor: usize,
    }

    impl Model for Script {
        fn forward(&mut self, batch: &[TokenRow]) -> Result<Vec<Vec<f32>>, ModelError> {
            let mut out = Vec::with_capacity(batch.len());
            for _ in batch {
                let row = self.rows.get(self.cursor).cloned().ok_or(ModelError)?;
                self.cursor += 1;
                out.push(row);
            }
            Ok(out)
        }
    }

    fn card() -> ModelCard {
        ModelCard {
            name: "toy".to_string(),
            context_length: 128,
            working_context: 128,
            block_count: 1,
            head_count: 1,
            head_count_kv: 1,
            embedding_length: 8,
            head_dim: 8,
            rope_freq_base: 10_000.0,
            eos_id: 2,
            add_bos: true,
            bos_id: 0,
            vocab_size: 3,
            tokens: ["<s>", "yo", "</s>"].map(str::to_string).to_vec(),
            chat_template: None,
        }
    }

    #[test]
    fn a_scripted_score_prints_the_decoded_piece() {
        let mut model = Script {
            rows: vec![
                vec![0.0, 0.0, 1.0],
                vec![0.0, 4.0, 0.0],
                vec![0.0, 0.0, 9.0],
            ],
            cursor: 0,
        };
        let text = continuation_text(&mut model, &card(), "yo", 8).unwrap();
        assert_eq!(text, "yo");
        assert_eq!(model.cursor, 3);
    }

    #[test]
    fn an_unencodable_prompt_is_not_scored() {
        let mut model = Script {
            rows: Vec::new(),
            cursor: 0,
        };
        let error = continuation_text(&mut model, &card(), "Z", 8).unwrap_err();
        assert!(matches!(error, ContinuationError::Encode(_)));
        assert_eq!(model.cursor, 0);
    }

    #[test]
    fn an_empty_prompt_does_not_open_a_model_file() {
        let error = generate_text(
            ["ingle", "generate", "--model", "missing.gguf", ""],
            None,
            "from stdin",
        )
        .unwrap_err();
        assert!(matches!(error, RunError::EmptyPrompt));
    }

    #[test]
    fn a_missing_model_file_is_a_startup_error() {
        let path = std::env::temp_dir().join("ingle-no-such-model.gguf");
        let _ = std::fs::remove_file(&path);
        let error = generate_text(
            [
                "ingle",
                "generate",
                "--model",
                path.to_str().expect("utf-8 temp path"),
                "hi",
            ],
            None,
            "",
        )
        .unwrap_err();
        match error {
            RunError::Startup(StartupError::FileNotFound { path: got }) => assert_eq!(got, path),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    fn serve_command(path: std::path::PathBuf) -> crate::cli::ServeCommand {
        crate::cli::ServeCommand {
            model: path,
            host: "192.0.2.1".to_string(),
            port: 9,
            api_key: None,
            max_body_bytes: 1_048_576,
            queue_capacity: 64,
            shutdown_timeout_ms: 10_000,
            max_context: 4096,
            kv_pool_mb: "auto".to_string(),
            max_seqs: 8,
            max_batch_tokens: 256,
            prefill_chunk: 128,
        }
    }

    #[test]
    fn max_seqs_outside_the_range_is_a_startup_error() {
        let mut command = serve_command(std::path::PathBuf::from("missing.gguf"));
        command.max_seqs = 0;
        let error = match open_serve(&command) {
            Err(error) => error,
            Ok(_) => panic!("expected max-seqs"),
        };
        match error {
            RunError::Startup(StartupError::MaxSeqs) => {}
            other => panic!("unexpected error: {other:?}"),
        }
        command.max_seqs = 65;
        let error = match open_serve(&command) {
            Err(error) => error,
            Ok(_) => panic!("expected max-seqs"),
        };
        match error {
            RunError::Startup(StartupError::MaxSeqs) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn a_short_prefill_chunk_is_a_startup_error() {
        let mut command = serve_command(std::path::PathBuf::from("missing.gguf"));
        command.prefill_chunk = 15;
        let error = match open_serve(&command) {
            Err(error) => error,
            Ok(_) => panic!("expected prefill-chunk"),
        };
        match error {
            RunError::Startup(StartupError::PrefillChunk) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn an_explicit_pool_below_64_is_a_startup_error() {
        let mut command = serve_command(std::path::PathBuf::from("missing.gguf"));
        command.kv_pool_mb = "63".to_string();
        let error = match open_serve(&command) {
            Err(error) => error,
            Ok(_) => panic!("expected kv pool"),
        };
        match error {
            RunError::Startup(StartupError::KvPoolTooSmall) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn a_missing_serve_model_is_reported_before_the_port_opens() {
        let path = std::env::temp_dir().join("ingle-no-such-serve-model.gguf");
        let _ = std::fs::remove_file(&path);
        let error = match open_serve(&serve_command(path.clone())) {
            Err(error) => error,
            Ok(_) => panic!("expected a missing file"),
        };
        match error {
            RunError::Startup(StartupError::FileNotFound { path: got }) => assert_eq!(got, path),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn an_unknown_flag_is_usage() {
        let error = generate_text(["ingle", "generate", "--nope"], None, "").unwrap_err();
        match error {
            RunError::Usage(error) => assert!(error.message.contains("--nope")),
            other => panic!("unexpected error: {other:?}"),
        }
    }
}
