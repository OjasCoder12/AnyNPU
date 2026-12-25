use anynpu_api::{compare_json, Runtime};
use anynpu_core::{Error, Json, Result};
use anynpu_llm::{llm_public_info_json, EngineConfig, LlmEngine, SamplingParams};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

fn print_json(value: &Json) {
    println!("{}", value.to_string_pretty());
}

fn parse_f64(text: &str) -> Result<f64> {
    text.parse::<f64>()
        .map_err(|_| Error::InvalidArgument(format!("invalid number {text:?}")))
}

fn parse_usize(text: &str) -> Result<usize> {
    text.parse::<usize>()
        .map_err(|_| Error::InvalidArgument(format!("invalid integer {text:?}")))
}

fn parse_samples(text: &str) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    for part in text.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        values.push(parse_f64(trimmed)?);
    }
    if values.is_empty() {
        return Err(Error::InvalidArgument("sample list is empty".into()));
    }
    Ok(values)
}

fn parse_token_ids(text: &str) -> Result<Vec<u32>> {
    let mut tokens = Vec::new();
    for part in text.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value = trimmed
            .parse::<u32>()
            .map_err(|_| Error::InvalidArgument(format!("invalid token id {trimmed:?}")))?;
        tokens.push(value);
    }
    if tokens.is_empty() {
        return Err(Error::InvalidArgument("token id list is empty".into()));
    }
    Ok(tokens)
}

fn next_value(args: &[String], index: &mut usize, flag: &str) -> Result<String> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| Error::InvalidArgument(format!("missing value for {flag}")))
}

#[derive(Default)]
struct LlmArgs {
    model: Option<String>,
    prompt: Option<String>,
    prompt_ids: Option<String>,
    max_tokens: Option<usize>,
    temperature: f64,
    top_k: i32,
    top_p: f64,
    seed: u64,
    quantize_q8: bool,
    quantize_q4: bool,
    threads: usize,
    repeat_penalty: f64,
    kv_blocks: usize,
    kv_block_size: usize,
    chunked_prefill: usize,
    batch_tokens: usize,
    max_seqs: usize,
    runs: usize,
    warmup: usize,
    json: bool,
}

impl LlmArgs {
    fn parse(args: &[String], allow_bench_flags: bool) -> Result<Self> {
        let mut parsed = Self {
            kv_blocks: 256,
            kv_block_size: 16,
            chunked_prefill: 128,
            batch_tokens: 256,
            max_seqs: 8,
            runs: 1,
            warmup: 0,
            repeat_penalty: 1.0,
            ..Self::default()
        };
        let mut index = 0usize;
        while index < args.len() {
            let flag = args[index].as_str();
            match flag {
                "--model" => parsed.model = Some(next_value(args, &mut index, flag)?),
                "--prompt" => parsed.prompt = Some(next_value(args, &mut index, flag)?),
                "--prompt-ids" => parsed.prompt_ids = Some(next_value(args, &mut index, flag)?),
                "--max-tokens" => parsed.max_tokens = Some(parse_usize(&next_value(args, &mut index, flag)?)?),
                "--temperature" => parsed.temperature = parse_f64(&next_value(args, &mut index, flag)?)?,
                "--top-k" => parsed.top_k = parse_f64(&next_value(args, &mut index, flag)?)? as i32,
                "--top-p" => parsed.top_p = parse_f64(&next_value(args, &mut index, flag)?)?,
                "--seed" => parsed.seed = parse_usize(&next_value(args, &mut index, flag)?)? as u64,
                "--kv-blocks" => parsed.kv_blocks = parse_usize(&next_value(args, &mut index, flag)?)?,
                "--kv-block-size" => parsed.kv_block_size = parse_usize(&next_value(args, &mut index, flag)?)?,
                "--chunked-prefill" => parsed.chunked_prefill = parse_usize(&next_value(args, &mut index, flag)?)?,
                "--batch-tokens" => parsed.batch_tokens = parse_usize(&next_value(args, &mut index, flag)?)?,
                "--max-seqs" => parsed.max_seqs = parse_usize(&next_value(args, &mut index, flag)?)?,
                "--quantize-q8" => parsed.quantize_q8 = true,
                "--quantize-q4" => parsed.quantize_q4 = true,
                "--threads" => parsed.threads = parse_usize(&next_value(args, &mut index, flag)?)?,
                "--repeat-penalty" => {
                    parsed.repeat_penalty = parse_f64(&next_value(args, &mut index, flag)?)?
                }
                "--json" => parsed.json = true,
                "--runs" if allow_bench_flags => parsed.runs = parse_usize(&next_value(args, &mut index, flag)?)?,
                "--warmup" if allow_bench_flags => parsed.warmup = parse_usize(&next_value(args, &mut index, flag)?)?,
                other if other.starts_with("--") => {
                    return Err(Error::InvalidArgument(format!("unknown flag {other}")))
                }
                other => {
                    if parsed.prompt.is_none() {
                        parsed.prompt = Some(other.to_string());
                    } else {
                        return Err(Error::InvalidArgument(format!("unexpected argument {other:?}")));
                    }
                }
            }
            index += 1;
        }
        Ok(parsed)
    }

    fn build_engine(&self) -> Result<LlmEngine> {
        let model = self
            .model
            .as_deref()
            .ok_or_else(|| Error::InvalidArgument("--model DIR is required".into()))?;
        let config = EngineConfig {
            max_batch_tokens: self.batch_tokens,
            max_num_seqs: self.max_seqs,
            chunked_prefill_tokens: self.chunked_prefill,
            max_waiting: 1024,
            kv_block_size: self.kv_block_size,
            kv_blocks: self.kv_blocks,
            quantize_q8: self.quantize_q8,
            quantize_q4: self.quantize_q4,
            threads: self.threads,
            repeat_penalty: self.repeat_penalty as f32,
        };
        LlmEngine::from_model_dir(Path::new(model), config)
    }

    fn sampling(&self) -> Result<SamplingParams> {
        SamplingParams::sampled(
            self.temperature as f32,
            if self.top_k > 0 {
                Some(self.top_k as usize)
            } else {
                None
            },
            if self.top_p > 0.0 && self.top_p <= 1.0 {
                Some(self.top_p as f32)
            } else {
                None
            },
            self.seed,
        )
    }

    fn prompt_tokens(&self, engine: &LlmEngine) -> Result<Vec<u32>> {
        if let Some(ids) = &self.prompt_ids {
            return parse_token_ids(ids);
        }
        if let Some(prompt) = &self.prompt {
            return engine.tokenizer().encode(prompt);
        }
        Err(Error::InvalidArgument(
            "provide --prompt TEXT or --prompt-ids ID,ID,...".into(),
        ))
    }
}

fn cmd_llm_generate(args: &[String]) -> Result<()> {
    let parsed = LlmArgs::parse(args, false)?;
    let mut engine = parsed.build_engine()?;
    let tokens = parsed.prompt_tokens(&engine)?;
    let max_tokens = parsed
        .max_tokens
        .ok_or_else(|| Error::InvalidArgument("--max-tokens is required".into()))?;
    let sampling = parsed.sampling()?;
    let output = if parsed.prompt_ids.is_some() {
        engine.generate_tokens(tokens, max_tokens, sampling)?
    } else {
        let prompt = parsed.prompt.clone().unwrap_or_default();
        engine.generate_text(&prompt, max_tokens, sampling)?
    };
    if parsed.json {
        print_json(&output.to_json());
    } else {
        println!("tokens: {:?}", output.tokens);
        println!("text: {}", output.text);
        println!(
            "finish={} prompt_tokens={} generated_tokens={} prefill_ms={:.3} decode_ms={:.3} total_ms={:.3}",
            output.finish_reason.as_str(),
            output.prompt_tokens,
            output.generated_tokens,
            output.prefill_ms,
            output.decode_ms,
            output.total_ms
        );
    }
    Ok(())
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let position = fraction.clamp(0.0, 1.0) * (sorted.len().saturating_sub(1)) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        sorted[lower]
    } else {
        sorted[lower] * (1.0 - (position - lower as f64)) + sorted[upper] * (position - lower as f64)
    }
}

fn cmd_llm_bench(args: &[String]) -> Result<()> {
    let parsed = LlmArgs::parse(args, true)?;
    let mut engine = parsed.build_engine()?;
    let tokens = parsed.prompt_tokens(&engine)?;
    let max_tokens = parsed
        .max_tokens
        .ok_or_else(|| Error::InvalidArgument("--max-tokens is required".into()))?;
    let sampling = parsed.sampling()?;
    for _ in 0..parsed.warmup {
        let _ = engine.generate_tokens(tokens.clone(), max_tokens, sampling.clone())?;
    }
    let mut results = Vec::new();
    let mut decode_ms_samples = Vec::new();
    let mut prefill_ms_samples = Vec::new();
    let mut token_counts = Vec::new();
    let mut last_tokens = Vec::new();
    for _ in 0..parsed.runs.max(1) {
        let started = Instant::now();
        let output = engine.generate_tokens(tokens.clone(), max_tokens, sampling.clone())?;
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        let tokens_per_s = if output.decode_ms > 0.0 {
            (output.generated_tokens as f64) / (output.decode_ms / 1000.0)
        } else if wall_ms > 0.0 {
            (output.generated_tokens as f64) / (wall_ms / 1000.0)
        } else {
            0.0
        };
        decode_ms_samples.push(output.decode_ms);
        prefill_ms_samples.push(output.prefill_ms);
        token_counts.push(output.generated_tokens);
        last_tokens = output.tokens.clone();
        let mut row = BTreeMap::new();
        row.insert("total_ms".into(), wall_ms.into());
        row.insert("prefill_ms".into(), output.prefill_ms.into());
        row.insert("decode_ms".into(), output.decode_ms.into());
        row.insert("generated_tokens".into(), output.generated_tokens.into());
        row.insert("tokens_per_s".into(), tokens_per_s.into());
        results.push(Json::Object(row));
    }
    let mut sorted = decode_ms_samples.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_decode = percentile(&sorted, 0.5);
    let p95_decode = percentile(&sorted, 0.95);
    let median_tokens = {
        let mut sorted_tokens = token_counts.clone();
        sorted_tokens.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        percentile(&sorted_tokens.iter().map(|v| *v as f64).collect::<Vec<_>>(), 0.5)
    };
    let tokens_per_s = if median_decode > 0.0 {
        median_tokens / (median_decode / 1000.0)
    } else {
        0.0
    };
    let stats = engine.stats().to_json();
    let mut root = BTreeMap::new();
    root.insert("runs".into(), parsed.runs.max(1).into());
    root.insert("warmup".into(), parsed.warmup.into());
    root.insert("prompt_tokens".into(), tokens.len().into());
    root.insert("max_new_tokens".into(), max_tokens.into());
    root.insert("median_decode_ms".into(), median_decode.into());
    root.insert("p95_decode_ms".into(), p95_decode.into());
    root.insert("tokens_per_s".into(), tokens_per_s.into());
    root.insert("decode_ms_runs".into(), Json::Array(decode_ms_samples.into_iter().map(Json::from).collect()));
    root.insert("prefill_ms_runs".into(), Json::Array(prefill_ms_samples.into_iter().map(Json::from).collect()));
    root.insert("results".into(), Json::Array(results));
    root.insert("last_tokens".into(), Json::Array(last_tokens.iter().map(|t| Json::from(*t)).collect()));
    root.insert("engine".into(), stats);
    let json = Json::Object(root);
    if parsed.json {
        print_json(&json);
    } else {
        println!(
            "runs={} warmup={} prompt_tokens={} generated_tokens={} median_decode_ms={:.2} p95_decode_ms={:.2} tokens_per_s={:.2}",
            parsed.runs.max(1),
            parsed.warmup,
            tokens.len(),
            median_tokens,
            median_decode,
            p95_decode,
            tokens_per_s
        );
    }
    Ok(())
}

fn help() {
    println!(
        "anynpu-rs {} — Rust runtime core CLI\n\n\
         Commands:\n  \
         version                     Print version and ABI\n  \
         info [--json]               Runtime/backend health and capability report\n  \
         capabilities [--json]       Device capability matrix\n  \
         memory-selftest [--json]    Memory subsystem self-test\n  \
         bench-compare --baseline 1,2 --candidate 1,2 [--min-improvement 0.05] [--json]\n  \
         llm-info [--json]           LLM runtime feature/architecture summary\n  \
         llm-generate --model DIR --prompt-ids 1,2,3 --max-tokens N [options]\n  \
         llm-bench --model DIR --prompt-ids 1,2,3 --max-tokens N --runs R [options]",
        anynpu_core::ANYNPU_CORE_VERSION
    );
}

fn run_command(runtime: &Runtime, args: &[String]) -> Result<()> {
    let command = args.first().map(String::as_str).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[][..] };
    let json_flag = rest.iter().any(|arg| arg == "--json");
    match command {
        "version" | "--version" | "-V" => {
            let mut map = BTreeMap::new();
            map.insert("version".into(), anynpu_core::ANYNPU_CORE_VERSION.into());
            map.insert(
                "backend_api_version".into(),
                anynpu_core::BACKEND_API_VERSION.into(),
            );
            map.insert("c_abi_version".into(), anynpu_core::C_ABI_VERSION.into());
            print_json(&Json::Object(map));
            Ok(())
        }
        "info" => {
            print_json(&runtime.info_json());
            Ok(())
        }
        "capabilities" => {
            let caps = runtime.capabilities_json()?;
            if json_flag {
                print_json(&caps);
            } else {
                for entry in caps.get("devices").and_then(Json::as_array).unwrap_or(&[]) {
                    let device = entry.get("device").unwrap();
                    println!(
                        "device {} ({}, {})",
                        device.get("id").and_then(Json::as_str).unwrap_or("?"),
                        device.get("vendor").and_then(Json::as_str).unwrap_or("?"),
                        device.get("name").and_then(Json::as_str).unwrap_or("?")
                    );
                }
                print_json(&caps);
            }
            Ok(())
        }
        "memory-selftest" => {
            let report = runtime.memory_selftest_json()?;
            print_json(&report);
            Ok(())
        }
        "bench-compare" => {
            let mut baseline: Option<String> = None;
            let mut candidate: Option<String> = None;
            let mut min_improvement = 0.05f64;
            let mut resamples = 2000usize;
            let mut seed = 1u64;
            let mut index = 0usize;
            while index < rest.len() {
                let flag = rest[index].as_str();
                match flag {
                    "--baseline" => baseline = Some(next_value(rest, &mut index, flag)?),
                    "--candidate" => candidate = Some(next_value(rest, &mut index, flag)?),
                    "--min-improvement" => {
                        min_improvement = parse_f64(&next_value(rest, &mut index, flag)?)?
                    }
                    "--resamples" => {
                        resamples = parse_usize(&next_value(rest, &mut index, flag)?)?
                    }
                    "--seed" => seed = parse_usize(&next_value(rest, &mut index, flag)?)? as u64,
                    "--json" => {}
                    other => {
                        return Err(Error::InvalidArgument(format!("unknown flag {other}")));
                    }
                }
                index += 1;
            }
            let baseline_text =
                baseline.ok_or_else(|| Error::InvalidArgument("--baseline is required".into()))?;
            let candidate_text =
                candidate.ok_or_else(|| Error::InvalidArgument("--candidate is required".into()))?;
            let baseline_samples = parse_samples(&baseline_text)?;
            let candidate_samples = parse_samples(&candidate_text)?;
            let report = compare_json(
                &baseline_samples,
                &candidate_samples,
                min_improvement,
                resamples,
                seed,
            );
            print_json(&report);
            Ok(())
        }
        "llm-info" => {
            print_json(&llm_public_info_json());
            Ok(())
        }
        "llm-generate" => cmd_llm_generate(rest),
        "llm-bench" => cmd_llm_bench(rest),
        "help" | "--help" | "-h" => {
            help();
            Ok(())
        }
        other => Err(Error::InvalidArgument(format!("unknown command {other:?}"))),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let runtime = Runtime::new();
    finish(run_command(&runtime, &args));
}

fn finish(result: Result<()>) {
    if let Err(error) = result {
        let mut map = BTreeMap::new();
        map.insert("ok".into(), false.into());
        map.insert("error".into(), error.to_string().into());
        map.insert("kind".into(), error.kind().into());
        eprintln!("{}", Json::Object(map).to_string_compact());
        std::process::exit(1);
    }
}
