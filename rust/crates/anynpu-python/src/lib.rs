//! Small documented C ABI surface consumed by the Python package via ctypes.
//!
//! Safety contract for every `extern "C"` function in this file:
//! - Callers must pass valid non-null pointers for lengths they provide.
//! - Strings returned by `*_json` functions are heap-allocated by Rust and must
//!   be released with `anynpu_rust_string_free` exactly once.
//! - Opaque handles (`NativeMemory`, `NativeLlmEngine`) are created and
//!   destroyed by their matching functions and are not thread-safe unless the
//!   caller serializes access.
//! - Every entry point wraps Rust execution in `catch_unwind` so a panic is
//!   converted to an error JSON payload instead of unwinding across FFI.
//!
//! Unsafe blocks in this crate are limited to pointer conversion and the
//! catch-unwind boundary; all core logic lives in safe Rust crates.

use anynpu_api::{compare_json, error_json, Runtime};
use anynpu_core::{Error, Json, Result, C_ABI_VERSION};
use anynpu_llm::{llm_public_info_json, EngineConfig, LlmEngine, SamplingParams};
use anynpu_memory::MemoryManager;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_last_error(error: &Error) {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = error_json(error).to_string_compact();
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = String::new());
}

fn json_to_c(json: &Json) -> *mut c_char {
    let text = json.to_string_compact();
    match CString::new(text) {
        Ok(value) => value.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

fn error_to_c(error: Error) -> *mut c_char {
    json_to_c(&error_json(&error))
}

unsafe fn c_str<'a>(pointer: *const c_char, name: &str) -> Result<&'a str> {
    if pointer.is_null() {
        return Err(Error::InvalidArgument(format!(
            "{name} pointer must not be null"
        )));
    }
    CStr::from_ptr(pointer)
        .to_str()
        .map_err(|_| Error::InvalidArgument(format!("{name} is not valid UTF-8")))
}

fn ffi_json<F>(name: &str, body: F) -> *mut c_char
where
    F: FnOnce() -> Result<Json>,
{
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(value)) => json_to_c(&value),
        Ok(Err(error)) => error_to_c(error),
        Err(_) => error_to_c(Error::Execution(format!(
            "Rust panic isolated in FFI function {name}"
        ))),
    }
}

#[no_mangle]
pub extern "C" fn anynpu_rust_abi_version() -> u32 {
    C_ABI_VERSION
}

/// Free a string returned by any `anynpu_rust_*_json` function.
///
/// Safety: `pointer` must be null or a pointer returned by this library that
/// has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_string_free(pointer: *mut c_char) {
    if !pointer.is_null() {
        drop(CString::from_raw(pointer));
    }
}

#[no_mangle]
pub extern "C" fn anynpu_rust_info_json() -> *mut c_char {
    ffi_json("info", || Ok(Runtime::new().info_json()))
}

#[no_mangle]
pub extern "C" fn anynpu_rust_capabilities_json() -> *mut c_char {
    ffi_json("capabilities", || Runtime::new().capabilities_json())
}

#[no_mangle]
pub extern "C" fn anynpu_rust_memory_selftest_json() -> *mut c_char {
    ffi_json("memory_selftest", || Runtime::new().memory_selftest_json())
}

// ---------------------------------------------------------------------------
// Bench comparison
// ---------------------------------------------------------------------------

/// Compare baseline (first) and candidate (second) latency samples.
///
/// Safety: `baseline` and `candidate` must point to `baseline_len` /
/// `candidate_len` f64 values.
#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_bench_compare_json(
    baseline: *const f64,
    baseline_len: usize,
    candidate: *const f64,
    candidate_len: usize,
    min_improvement: f64,
    resamples: usize,
    seed: u64,
) -> *mut c_char {
    ffi_json("bench_compare", || {
        if baseline_len == 0 || candidate_len == 0 {
            return Err(Error::InvalidArgument(
                "baseline and candidate sample arrays must not be empty".into(),
            ));
        }
        if baseline.is_null() || candidate.is_null() {
            return Err(Error::InvalidArgument(
                "sample pointers must not be null".into(),
            ));
        }
        let baseline_slice = std::slice::from_raw_parts(baseline, baseline_len);
        let candidate_slice = std::slice::from_raw_parts(candidate, candidate_len);
        Ok(compare_json(
            baseline_slice,
            candidate_slice,
            min_improvement,
            resamples,
            seed,
        ))
    })
}

// ---------------------------------------------------------------------------
// Native memory manager handle
// ---------------------------------------------------------------------------

struct NativeMemoryState {
    manager: MemoryManager,
    allocations: BTreeMap<u64, anynpu_memory::Allocation>,
    next_handle_id: u64,
}

struct NativeMemory {
    state: std::sync::Mutex<NativeMemoryState>,
}

#[no_mangle]
pub extern "C" fn anynpu_rust_memory_create(total_bytes: u64) -> *mut c_void {
    if total_bytes == 0 {
        return ptr::null_mut();
    }
    let native = NativeMemory {
        state: std::sync::Mutex::new(NativeMemoryState {
            manager: MemoryManager::new("python-device", "device", total_bytes as usize),
            allocations: BTreeMap::new(),
            next_handle_id: 1,
        }),
    };
    Box::into_raw(Box::new(native)) as *mut c_void
}

unsafe fn memory_ref<'a>(handle: *mut c_void) -> Result<&'a NativeMemory> {
    if handle.is_null() {
        return Err(Error::InvalidArgument(
            "memory handle must not be null".into(),
        ));
    }
    Ok(&*(handle as *const NativeMemory))
}

/// Allocate `size` bytes; returns a positive allocation id or -1 on failure.
/// The last error is stored thread-locally and readable via
/// `anynpu_rust_last_error_json`.
#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_memory_alloc(handle: *mut c_void, size: u64) -> i64 {
    clear_last_error();
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<u64> {
        let memory = memory_ref(handle)?;
        let mut state = memory
            .state
            .lock()
            .map_err(|_| Error::Execution("native memory lock poisoned".into()))?;
        let allocation = state.manager.allocate(size as usize, "python")?;
        let id = state.next_handle_id;
        state.next_handle_id += 1;
        state.allocations.insert(id, allocation);
        Ok(id)
    }));
    match result {
        Ok(Ok(id)) => id as i64,
        Ok(Err(error)) => {
            set_last_error(&error);
            -1
        }
        Err(_) => {
            set_last_error(&Error::Execution("panic in memory_alloc".into()));
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_memory_free(handle: *mut c_void, id: u64) -> i32 {
    clear_last_error();
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        let memory = memory_ref(handle)?;
        let mut state = memory
            .state
            .lock()
            .map_err(|_| Error::Execution("native memory lock poisoned".into()))?;
        let Some(allocation) = state.allocations.remove(&id) else {
            return Err(Error::NotFound(format!("allocation id {id}")));
        };
        drop(allocation);
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(error)) => {
            set_last_error(&error);
            -1
        }
        Err(_) => {
            set_last_error(&Error::Execution("panic in memory_free".into()));
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_memory_record_transfer(
    handle: *mut c_void,
    direction: i32,
    bytes: u64,
) -> i32 {
    clear_last_error();
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        let memory = memory_ref(handle)?;
        let direction = match direction {
            0 => anynpu_memory::TransferDirection::HostToDevice,
            1 => anynpu_memory::TransferDirection::DeviceToHost,
            2 => anynpu_memory::TransferDirection::DeviceToDevice,
            3 => anynpu_memory::TransferDirection::HostToHost,
            other => {
                return Err(Error::InvalidArgument(format!(
                    "invalid transfer direction code {other}"
                )))
            }
        };
        let direction_enum = direction;
        let state = memory
            .state
            .lock()
            .map_err(|_| Error::Execution("native memory lock poisoned".into()))?;
        let manager = state.manager.clone();
        drop(state);
        manager.record_transfer(direction_enum, bytes as usize)
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(error)) => {
            set_last_error(&error);
            -1
        }
        Err(_) => {
            set_last_error(&Error::Execution(
                "panic in memory_record_transfer".into(),
            ));
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_memory_synchronize(handle: *mut c_void) -> i64 {
    clear_last_error();
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<u64> {
        let memory = memory_ref(handle)?;
        let state = memory
            .state
            .lock()
            .map_err(|_| Error::Execution("native memory lock poisoned".into()))?;
        let manager = state.manager.clone();
        drop(state);
        manager.synchronize()
    }));
    match result {
        Ok(Ok(pending)) => pending as i64,
        Ok(Err(error)) => {
            set_last_error(&error);
            -1
        }
        Err(_) => {
            set_last_error(&Error::Execution("panic in memory_synchronize".into()));
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_memory_stats_json(handle: *mut c_void) -> *mut c_char {
    ffi_json("memory_stats", || {
        let memory = memory_ref(handle)?;
        let state = memory
            .state
            .lock()
            .map_err(|_| Error::Execution("native memory lock poisoned".into()))?;
        Ok(state.manager.stats()?.to_json())
    })
}

#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_memory_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut NativeMemory));
    }
}

#[no_mangle]
pub extern "C" fn anynpu_rust_last_error_json() -> *mut c_char {
    LAST_ERROR.with(|slot| {
        let borrow = slot.borrow();
        let text = if borrow.is_empty() {
            r#"{"ok":false,"error":"no error recorded"}"#.to_string()
        } else {
            borrow.clone()
        };
        drop(borrow);
        match CString::new(text) {
            Ok(value) => value.into_raw(),
            Err(_) => ptr::null_mut(),
        }
    })
}

// ---------------------------------------------------------------------------
// LLM engine handle
// ---------------------------------------------------------------------------

struct NativeLlmEngine {
    engine: std::sync::Mutex<LlmEngine>,
}

fn create_llm_engine(
    directory: &str,
    quantize_mode: i32,
    threads: u32,
    repeat_penalty: f32,
    kv_blocks: usize,
    kv_block_size: usize,
    chunked_prefill_tokens: usize,
    max_batch_tokens: usize,
    max_num_seqs: usize,
) -> Result<*mut c_void> {
    let (quantize_q8, quantize_q4) = match quantize_mode {
        0 => (false, false),
        1 => (true, false),
        2 => (false, true),
        other => {
            return Err(Error::InvalidArgument(format!(
                "unknown quantization mode {other}; expected 0 (none), 1 (q8) or 2 (q4)"
            )))
        }
    };
    let config = EngineConfig {
        max_batch_tokens: max_batch_tokens.max(1),
        max_num_seqs: max_num_seqs.max(1),
        chunked_prefill_tokens: chunked_prefill_tokens.max(1),
        max_waiting: 1024,
        kv_block_size: kv_block_size.max(1),
        kv_blocks: kv_blocks.max(1),
        quantize_q8,
        quantize_q4,
        threads: threads as usize,
        repeat_penalty: if repeat_penalty.is_finite() && repeat_penalty > 0.0 {
            repeat_penalty
        } else {
            1.0
        },
    };
    let engine = LlmEngine::from_model_dir(std::path::Path::new(directory), config)?;
    Ok(Box::into_raw(Box::new(NativeLlmEngine {
        engine: std::sync::Mutex::new(engine),
    })) as *mut c_void)
}

fn ffi_handle<F>(name: &str, body: F) -> *mut c_void
where
    F: FnOnce() -> Result<*mut c_void>,
{
    let result = catch_unwind(AssertUnwindSafe(body));
    match result {
        Ok(Ok(pointer)) => pointer,
        Ok(Err(error)) => {
            set_last_error(&error);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error(&Error::Execution(format!(
                "Rust panic isolated in FFI function {name}"
            )));
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_llm_create(
    model_dir: *const c_char,
    quantize_q8: i32,
    kv_blocks: usize,
    kv_block_size: usize,
    chunked_prefill_tokens: usize,
    max_batch_tokens: usize,
    max_num_seqs: usize,
) -> *mut c_void {
    clear_last_error();
    ffi_handle("llm_create", || {
        let directory = c_str(model_dir, "model_dir")?;
        create_llm_engine(
            directory,
            if quantize_q8 != 0 { 1 } else { 0 },
            0,
            1.0,
            kv_blocks,
            kv_block_size,
            chunked_prefill_tokens,
            max_batch_tokens,
            max_num_seqs,
        )
    })
}

/// Extended creation entry point: `quantize_mode` is 0 (none), 1 (Q8) or
/// 2 (Q4), `threads` of 0 selects the automatic CPU worker count, and
/// `repeat_penalty` of 1.0 disables repetition penalty.
#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_llm_create_with_options(
    model_dir: *const c_char,
    quantize_mode: i32,
    threads: u32,
    repeat_penalty: f32,
    kv_blocks: usize,
    kv_block_size: usize,
    chunked_prefill_tokens: usize,
    max_batch_tokens: usize,
    max_num_seqs: usize,
) -> *mut c_void {
    clear_last_error();
    ffi_handle("llm_create_with_options", || {
        let directory = c_str(model_dir, "model_dir")?;
        create_llm_engine(
            directory,
            quantize_mode,
            threads,
            repeat_penalty,
            kv_blocks,
            kv_block_size,
            chunked_prefill_tokens,
            max_batch_tokens,
            max_num_seqs,
        )
    })
}

unsafe fn llm_ref<'a>(handle: *mut c_void) -> Result<&'a NativeLlmEngine> {
    if handle.is_null() {
        return Err(Error::InvalidArgument(
            "LLM engine handle must not be null".into(),
        ));
    }
    Ok(&*(handle as *const NativeLlmEngine))
}

#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_llm_stats_json(handle: *mut c_void) -> *mut c_char {
    ffi_json("llm_stats", || {
        let native = llm_ref(handle)?;
        let engine = native
            .engine
            .lock()
            .map_err(|_| Error::Execution("LLM engine lock poisoned".into()))?;
        Ok(engine.stats().to_json())
    })
}

/// Generate tokens from pre-encoded prompt token ids using the persistent
/// engine handle. Returns the GenerationOutput JSON.
#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_llm_generate_tokens_json(
    handle: *mut c_void,
    prompt_ids: *const u32,
    prompt_len: usize,
    max_new_tokens: usize,
    temperature: f64,
    top_k: i32,
    top_p: f64,
    seed: u64,
) -> *mut c_char {
    ffi_json("llm_generate_tokens", || {
        let native = llm_ref(handle)?;
        let mut engine = native
            .engine
            .lock()
            .map_err(|_| Error::Execution("LLM engine lock poisoned".into()))?;
        if prompt_len == 0 || prompt_ids.is_null() {
            return Err(Error::InvalidArgument(
                "prompt_ids must contain at least one token".into(),
            ));
        }
        let ids = std::slice::from_raw_parts(prompt_ids, prompt_len).to_vec();
        let sampling = SamplingParams::sampled(
            temperature as f32,
            if top_k > 0 { Some(top_k as usize) } else { None },
            if top_p > 0.0 && top_p <= 1.0 {
                Some(top_p as f32)
            } else {
                None
            },
            seed,
        )?;
        let output = engine.generate_tokens(ids, max_new_tokens, sampling)?;
        Ok(output.to_json())
    })
}

/// Generate from a text prompt using the engine's loaded tokenizer.
#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_llm_generate_text_json(
    handle: *mut c_void,
    prompt: *const c_char,
    max_new_tokens: usize,
    temperature: f64,
    top_k: i32,
    top_p: f64,
    seed: u64,
) -> *mut c_char {
    ffi_json("llm_generate_text", || {
        let native = llm_ref(handle)?;
        let mut engine = native
            .engine
            .lock()
            .map_err(|_| Error::Execution("LLM engine lock poisoned".into()))?;
        let prompt_text = c_str(prompt, "prompt")?;
        let sampling = SamplingParams::sampled(
            temperature as f32,
            if top_k > 0 { Some(top_k as usize) } else { None },
            if top_p > 0.0 && top_p <= 1.0 {
                Some(top_p as f32)
            } else {
                None
            },
            seed,
        )?;
        let output = engine.generate_text(prompt_text, max_new_tokens, sampling)?;
        Ok(output.to_json())
    })
}

/// Token-level streaming generation with an optional C callback and
/// cancellation flag.
///
/// Safety:
/// - `prompt_ids` must point to `prompt_len` u32 values.
/// - `cancel_ptr`, when non-null, must point to one readable byte that the
///   caller keeps valid for the duration of this call; any non-zero value
///   requests cancellation.
/// - `callback`, when non-null, is invoked for every generated token with
///   `userdata`; it must not call back into this engine handle.
#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_llm_generate_tokens_streaming_json(
    handle: *mut c_void,
    prompt_ids: *const u32,
    prompt_len: usize,
    max_new_tokens: usize,
    temperature: f64,
    top_k: i32,
    top_p: f64,
    seed: u64,
    cancel_ptr: *const u8,
    callback: *const c_void,
    userdata: *mut c_void,
) -> *mut c_char {
    ffi_json("llm_generate_tokens_streaming", || {
        let native = llm_ref(handle)?;
        if prompt_len == 0 || prompt_ids.is_null() {
            return Err(Error::InvalidArgument(
                "prompt_ids must contain at least one token".into(),
            ));
        }
        let ids = std::slice::from_raw_parts(prompt_ids, prompt_len).to_vec();
        let sampling = SamplingParams::sampled(
            temperature as f32,
            if top_k > 0 { Some(top_k as usize) } else { None },
            if top_p > 0.0 && top_p <= 1.0 {
                Some(top_p as f32)
            } else {
                None
            },
            seed,
        )?;
        let cancel_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        if !cancel_ptr.is_null() && unsafe { *cancel_ptr != 0 } {
            cancel_flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let stop_watcher = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watcher = if !cancel_ptr.is_null() {
            let flag = cancel_flag.clone();
            let stop = stop_watcher.clone();
            let pointer = cancel_ptr as usize;
            Some(std::thread::spawn(move || {
                let pointer = pointer as *const u8;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let cancelled = unsafe { *pointer != 0 };
                    if cancelled {
                        flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }))
        } else {
            None
        };
        let token_callback: Option<extern "C" fn(*mut c_void, u32)> =
            if callback.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*const c_void, extern "C" fn(*mut c_void, u32)>(callback))
            };
        let result = {
            let mut engine = native
                .engine
                .lock()
                .map_err(|_| Error::Execution("LLM engine lock poisoned".into()))?;
            let mut on_token = |token: u32| {
                if let Some(callback_fn) = token_callback {
                    callback_fn(userdata, token);
                }
            };
            engine.generate_tokens_streaming(
                ids,
                max_new_tokens,
                sampling,
                Some(cancel_flag.as_ref()),
                Some(&mut on_token),
            )
        };
        stop_watcher.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(handle) = watcher {
            let _ = handle.join();
        }
        Ok(result?.to_json())
    })
}

#[no_mangle]
pub unsafe extern "C" fn anynpu_rust_llm_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut NativeLlmEngine));
    }
}

#[no_mangle]
pub extern "C" fn anynpu_rust_llm_info_json() -> *mut c_char {
    ffi_json("llm_info", || Ok(llm_public_info_json()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_metadata_and_bench_compare_roundtrip() {
        assert_eq!(anynpu_rust_abi_version(), C_ABI_VERSION);
        let baseline = [10.0f64, 10.2, 9.8, 10.1];
        let candidate = [2.0f64, 2.1, 1.9, 2.05];
        unsafe {
            let pointer = anynpu_rust_bench_compare_json(
                baseline.as_ptr(),
                baseline.len(),
                candidate.as_ptr(),
                candidate.len(),
                0.05,
                500,
                1,
            );
            assert!(!pointer.is_null());
            let text = CStr::from_ptr(pointer).to_str().unwrap().to_string();
            anynpu_rust_string_free(pointer);
            let json = Json::parse(&text).unwrap();
            assert_eq!(json.get("ok").unwrap().as_bool(), Some(true));
            assert!(json
                .get("comparison")
                .unwrap()
                .get("significant")
                .unwrap()
                .as_bool()
                .unwrap());

            let null_pointer = anynpu_rust_bench_compare_json(
                std::ptr::null(),
                0,
                candidate.as_ptr(),
                candidate.len(),
                0.05,
                200,
                1,
            );
            let text = CStr::from_ptr(null_pointer).to_str().unwrap().to_string();
            anynpu_rust_string_free(null_pointer);
            assert_eq!(Json::parse(&text).unwrap().get("ok").unwrap().as_bool(), Some(false));
        }
    }

    #[test]
    fn native_memory_handle_enforces_limits_and_reports_stats() {
        unsafe {
            let handle = anynpu_rust_memory_create(1024);
            assert!(!handle.is_null());
            let first = anynpu_rust_memory_alloc(handle, 512);
            assert!(first > 0);
            let second = anynpu_rust_memory_alloc(handle, 512);
            assert!(second > 0);
            let failed = anynpu_rust_memory_alloc(handle, 64);
            assert_eq!(failed, -1);
            let error_ptr = anynpu_rust_last_error_json();
            let error_text = CStr::from_ptr(error_ptr).to_str().unwrap().to_string();
            anynpu_rust_string_free(error_ptr);
            assert!(error_text.contains("out of memory"));

            assert_eq!(anynpu_rust_memory_free(handle, first as u64), 0);
            let reused = anynpu_rust_memory_alloc(handle, 256);
            assert!(reused > 0);
            assert_eq!(
                anynpu_rust_memory_record_transfer(handle, 0, 128),
                0
            );
            assert_eq!(anynpu_rust_memory_synchronize(handle), 1);
            let stats_ptr = anynpu_rust_memory_stats_json(handle);
            let stats_text = CStr::from_ptr(stats_ptr).to_str().unwrap().to_string();
            anynpu_rust_string_free(stats_ptr);
            let stats = Json::parse(&stats_text).unwrap();
            assert_eq!(stats.get("reuse_count").unwrap().as_u64(), Some(1));
            assert_eq!(stats.get("failed_allocations").unwrap().as_u64(), Some(1));
            assert_eq!(stats.get("host_to_device_bytes").unwrap().as_u64(), Some(128));
            anynpu_rust_memory_destroy(handle);
        }
    }
}
