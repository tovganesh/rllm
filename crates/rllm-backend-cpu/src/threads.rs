//! Thread-pool sizing for the CPU backend.
//!
//! Kernels synchronise many times per token, so every task waits for the slowest worker.
//! On CPUs with performance and efficiency cores (Apple Silicon), the global Rayon pool
//! uses only the performance cores. The decode pool ([`crate::pool`]) hands out tasks
//! dynamically, so slower cores just take fewer: with enough work per step (matrices of
//! a model with hidden size >= 1024) it also uses up to as many efficiency cores as
//! there are performance cores ([`hint_model_width`]; Llama-3.2-1B decode on an M4,
//! 4 -> 8 threads: Q8_0 +33%, Q4_K_M +24%), while for small models (SmolLM2-135M) the
//! efficiency cores become stragglers and it keeps the performance cores. Large
//! integer GEMMs (prefill), made of many equal tasks that work stealing balances across
//! fast and slow cores, run on a second pool with every core ([`run_large`]):
//! Llama-3.2-1B Q8_0 128-token prompts on an M4 (4+6 cores) 391 -> 564 tok/s. Small
//! ones stay on the performance cores (all cores made SmolLM2-135M 128-token prompts
//! 35% slower).
//!
//! Intel hybrid CPUs on Windows size only the decode pool this way; the Rayon pool keeps
//! every logical processor. Decode with all 20 threads of an i9-13900H (6+8 cores) was
//! the slowest setting measured, because every step waits for each worker and some share
//! a core or are preempted. Prompts are balanced by work stealing, and a Rayon pool of
//! the 6 performance cores made Llama-3.2-1B Q4_K_M prompts 8% slower.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Worker count for the decode pool, set by [`init_thread_pool`] (0 = unset).
static DECODE_THREADS: AtomicUsize = AtomicUsize::new(0);
/// Whether the thread count was chosen explicitly (`--threads`, `RAYON_NUM_THREADS`);
/// then no extra all-core pool is used.
static EXPLICIT: AtomicBool = AtomicBool::new(false);

/// Multiply-adds from which an integer GEMM uses every core ([`run_large`]).
pub const LARGE_GEMM_MACS: usize = 1 << 29;

/// Physical cores by kind, on a CPU that has both performance and efficiency cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HybridCores {
    performance: usize,
    efficiency: usize,
}

/// Core counts of a hybrid CPU (Apple Silicon, or Intel 12th gen and later on
/// Windows). `None` when all cores are alike or the OS does not say.
fn hybrid_cores() -> Option<HybridCores> {
    static CORES: OnceLock<Option<HybridCores>> = OnceLock::new();
    *CORES.get_or_init(detect_hybrid_cores)
}

#[cfg(target_os = "macos")]
fn detect_hybrid_cores() -> Option<HybridCores> {
    use std::ffi::{c_char, c_int, c_void};
    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let mut value: c_int = 0;
    let mut len = std::mem::size_of::<c_int>();
    // SAFETY: valid NUL-terminated name, output buffer of the declared size.
    let rc = unsafe {
        sysctlbyname(
            c"hw.perflevel0.physicalcpu".as_ptr(),
            &mut value as *mut c_int as *mut c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && value > 0).then(|| HybridCores {
        performance: value as usize,
        efficiency: all_cores().saturating_sub(value as usize),
    })
}

#[cfg(windows)]
fn detect_hybrid_cores() -> Option<HybridCores> {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut c_void, len: *mut u32) -> i32;
    }
    let mut len = 0u32;
    // SAFETY: a null buffer with length 0 only asks for the required size.
    unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) };
    // u64 elements: the records hold pointer-sized fields.
    let mut buf = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: the buffer has at least `len` writable, suitably aligned bytes.
    let ok = unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr().cast(), &mut len) };
    if ok == 0 {
        return None;
    }
    let bytes: Vec<u8> = buf.iter().flat_map(|w| w.to_ne_bytes()).collect();
    count_core_records(bytes.get(..len as usize)?)
}

#[cfg(not(any(target_os = "macos", windows)))]
fn detect_hybrid_cores() -> Option<HybridCores> {
    None
}

/// `RelationProcessorCore`: one record per physical core.
#[cfg(any(windows, test))]
const RELATION_PROCESSOR_CORE: u32 = 0;

/// Counts the cores in a list of `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` records:
/// `Relationship: u32`, `Size: u32` (of the whole record), then for a core
/// `Flags: u8`, `EfficiencyClass: u8` and fields not needed here. The cores with the
/// highest class are the performance cores; `None` if there is only one class.
#[cfg(any(windows, test))]
fn count_core_records(mut records: &[u8]) -> Option<HybridCores> {
    let mut classes = Vec::new();
    while !records.is_empty() {
        let word = |at: usize| Some(u32::from_ne_bytes(records.get(at..at + 4)?.try_into().ok()?));
        let (relationship, size) = (word(0)?, word(4)? as usize);
        if size < 10 || size > records.len() {
            return None;
        }
        if relationship == RELATION_PROCESSOR_CORE {
            classes.push(records[9]);
        }
        records = &records[size..];
    }
    let fastest = *classes.iter().max()?;
    let performance = classes.iter().filter(|&&c| c == fastest).count();
    let efficiency = classes.len() - performance;
    (efficiency > 0).then_some(HybridCores {
        performance,
        efficiency,
    })
}

/// Default size of the global Rayon pool: performance cores on Apple Silicon, otherwise
/// the available parallelism reported by the OS.
pub fn default_num_threads() -> usize {
    match hybrid_cores() {
        Some(c) if cfg!(target_os = "macos") => c.performance,
        _ => all_cores(),
    }
}

/// Default size of the decode pool: the performance cores of a hybrid CPU, otherwise
/// the available parallelism reported by the OS.
fn default_decode_threads() -> usize {
    hybrid_cores().map_or_else(all_cores, |c| c.performance)
}

/// Efficiency cores of a hybrid CPU (0 elsewhere or when unknown).
fn efficiency_cores() -> usize {
    hybrid_cores().map_or(0, |c| c.efficiency)
}

/// Hidden size from which decode uses efficiency cores too.
pub const WIDE_MODEL_HIDDEN: usize = 1024;

/// Tells the CPU backend the hidden size of the model about to run, before the decode
/// pool starts: models at least [`WIDE_MODEL_HIDDEN`] wide decode on the performance
/// cores plus up to as many efficiency cores. Ignored after an explicit thread count
/// or once the decode pool exists.
pub fn hint_model_width(hidden_size: usize) {
    if EXPLICIT.load(Ordering::Relaxed) || crate::pool::started() {
        return;
    }
    let p = default_decode_threads();
    let n = if hidden_size >= WIDE_MODEL_HIDDEN {
        p + efficiency_cores().min(p)
    } else {
        p
    };
    DECODE_THREADS.store(n, Ordering::Relaxed);
}

/// All cores reported by the OS.
pub fn all_cores() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Threads of the low-latency decode pool: what [`init_thread_pool`] chose, else
/// the performance cores of a hybrid CPU or, elsewhere, every logical processor.
pub fn decode_threads() -> usize {
    match DECODE_THREADS.load(Ordering::Relaxed) {
        0 => default_decode_threads(),
        n => n,
    }
}

/// Runs `f` (a GEMM of `macs` multiply-adds whose parallel loops use Rayon) on a pool
/// with every core when it is large enough and the thread count was not set
/// explicitly; otherwise on the current pool.
pub fn run_large<R: Send>(macs: usize, f: impl FnOnce() -> R + Send) -> R {
    static ALL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    if macs < LARGE_GEMM_MACS || EXPLICIT.load(Ordering::Relaxed) {
        return f();
    }
    let pool = ALL.get_or_init(|| {
        let n = all_cores();
        (n > rayon::current_num_threads())
            .then(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .thread_name(|i| format!("rllm-gemm-{i}"))
                    .build()
                    .ok()
            })
            .flatten()
    });
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}

/// Threads that [`run_large`] runs a GEMM of `macs` multiply-adds on.
pub fn gemm_threads(macs: usize) -> usize {
    if macs >= LARGE_GEMM_MACS && !EXPLICIT.load(Ordering::Relaxed) {
        all_cores().max(rayon::current_num_threads())
    } else {
        rayon::current_num_threads()
    }
    .max(1)
}

/// `PROCESS_POWER_THROTTLING_STATE` of the Windows API.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PowerThrottling {
    version: u32,
    control_mask: u32,
    state_mask: u32,
}

#[cfg(windows)]
impl PowerThrottling {
    /// `PROCESS_POWER_THROTTLING_EXECUTION_SPEED`.
    const EXECUTION_SPEED: u32 = 1;

    /// Always throttled (`true`) or never (`false`), instead of whenever Windows decides.
    fn execution_speed(throttled: bool) -> Self {
        Self {
            version: 1,
            control_mask: Self::EXECUTION_SPEED,
            state_mask: if throttled { Self::EXECUTION_SPEED } else { 0 },
        }
    }

    /// Applies the setting to this process; `false` if Windows refuses it.
    fn apply(mut self) -> bool {
        use std::ffi::c_void;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn SetProcessInformation(process: *mut c_void, class: i32, info: *mut c_void, size: u32) -> i32;
        }
        const PROCESS_POWER_THROTTLING: i32 = 4;
        // SAFETY: the pseudo-handle of this process, and a struct of the declared size.
        unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                PROCESS_POWER_THROTTLING,
                (&mut self as *mut Self).cast(),
                std::mem::size_of::<Self>() as u32,
            ) != 0
        }
    }
}

/// Asks Windows not to slow this process down to save power. In the "best power
/// efficiency" mode Windows runs programs without a foreground window at low clocks and
/// on the efficiency cores: Llama-3.2-1B Q4_K_M on an i9-13900H dropped from 47 to 8
/// tok/s. Does nothing elsewhere, or on versions of Windows without the setting.
fn disable_power_throttling() {
    #[cfg(windows)]
    PowerThrottling::execution_speed(false).apply();
}

/// Configures the thread pools. Precedence for the global Rayon pool and the decode
/// pool: `threads` argument, then the `RAYON_NUM_THREADS` environment variable, then
/// each pool's default ([`default_num_threads`], [`decode_threads`]). Without an explicit count, large GEMMs also use an all-core
/// pool ([`run_large`]). Returns the Rayon thread count. Has no effect on a pool that
/// already exists. On Windows it also opts this process out of power throttling.
pub fn init_thread_pool(threads: Option<usize>) -> usize {
    disable_power_throttling();
    let explicit = threads
        .or_else(|| std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.parse().ok()))
        .filter(|&n| n > 0);
    EXPLICIT.store(explicit.is_some(), Ordering::Relaxed);
    let n = explicit.unwrap_or_else(default_num_threads);
    DECODE_THREADS.store(explicit.unwrap_or_else(default_decode_threads), Ordering::Relaxed);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("rllm-cpu-{i}"))
        .build_global();
    rayon::current_num_threads()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(relationship: u32, size: usize, class: u8) -> Vec<u8> {
        let mut r = vec![0xAAu8; size];
        r[..4].copy_from_slice(&relationship.to_ne_bytes());
        r[4..8].copy_from_slice(&(size as u32).to_ne_bytes());
        r[9] = class;
        r
    }

    #[test]
    fn counts_cores_by_efficiency_class() {
        // An i9-13900H: 6 performance and 8 efficiency cores.
        let mut cpu: Vec<u8> = (0..14).flat_map(|i| record(0, 48, (i < 6) as u8)).collect();
        let want = Some(HybridCores {
            performance: 6,
            efficiency: 8,
        });
        assert_eq!(count_core_records(&cpu), want);
        // Records of another kind and of another size are stepped over.
        cpu.splice(0..0, record(3, 80, 9));
        assert_eq!(count_core_records(&cpu), want);
    }

    #[test]
    fn uniform_or_malformed_core_lists_are_not_hybrid() {
        let uniform: Vec<u8> = (0..8).flat_map(|_| record(0, 48, 0)).collect();
        assert_eq!(count_core_records(&uniform), None);
        assert_eq!(count_core_records(&[]), None);
        // Truncated list, and a zero size that would never advance.
        let two = [record(0, 48, 1), record(0, 48, 0)].concat();
        assert_eq!(count_core_records(&two[..90]), None);
        let mut stuck = two.clone();
        stuck[4..8].fill(0);
        assert_eq!(count_core_records(&stuck), None);
    }

    #[cfg(windows)]
    #[test]
    fn init_opts_out_of_power_throttling() {
        use std::ffi::c_void;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn GetProcessInformation(process: *mut c_void, class: i32, info: *mut c_void, size: u32) -> i32;
        }
        let current = || {
            let mut state = PowerThrottling {
                version: 1,
                ..Default::default()
            };
            let size = std::mem::size_of::<PowerThrottling>() as u32;
            // SAFETY: this process's pseudo-handle and a writable struct of `size` bytes.
            let ok = unsafe {
                GetProcessInformation(
                    GetCurrentProcess(),
                    4,
                    (&mut state as *mut PowerThrottling).cast(),
                    size,
                )
            };
            (ok != 0).then_some(state)
        };
        if !PowerThrottling::execution_speed(true).apply() || current().is_none() {
            eprintln!("skipping: this Windows has no power throttling setting");
            return;
        }
        assert_eq!(current(), Some(PowerThrottling::execution_speed(true)));
        init_thread_pool(None);
        assert_eq!(current(), Some(PowerThrottling::execution_speed(false)));
    }

    #[test]
    fn detected_counts_fit_the_machine() {
        if let Some(c) = hybrid_cores() {
            eprintln!("{c:?}");
            assert!(c.performance > 0, "{c:?}"); // macOS VMs report no efficiency cores
            assert!(c.performance + c.efficiency <= all_cores());
            assert_eq!(default_decode_threads(), c.performance);
        } else {
            assert_eq!(default_decode_threads(), all_cores());
        }
    }
}
