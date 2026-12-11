//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Convolution runs on a thread of ours (`LARP_AUDIO_ASYNC=0`
//! finishes it inside the submit call, as before). `submitted` is published
//! in the call; `completed` follows the write of the output.
//!
//! Mono 1024-sample convolution streams are computed on the CPU using
//! partitioned frequency-domain convolution ([`convolution`]) with a 1024-point
//! real-to-complex and complex-to-real FFT ([`fft`]). Unsupported stream kinds,
//! channel counts, or block sizes output silence.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock};

mod convolution;
mod fft;

use convolution::ConvolutionState;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_SIZE: usize = 1024;

/// Whether the CPU convolution reverb is enabled. Read once so the audio
/// command path does not query the process environment for every block.
#[cfg(test)]
fn reverb_enabled_value(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

fn reverb_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = crate::settings::dsp_reverb_on();
        if !enabled {
            tracing::info!("audio DSP: CPU convolution reverb disabled; passing dry input through");
        }
        enabled
    })
}

/// Dry bypass for a convolution stream, preserving the DSP command's gain ramp.
fn dry_passthrough(input: &[f32], output: &mut [f32], gains: [f32; 2]) {
    let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
    for i in 0..BLOCK_SIZE {
        output[i] = input[i] * (gains[0] + gain_step * i as f32);
    }
}

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
    jobs: Mutex<DspJobs>,
    wake: Condvar,
    off_mixer: AtomicBool,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

struct DspJobs {
    queue: VecDeque<DspJob>,
    stop: bool,
}

struct DspJob {
    /// The stream, alive until its in-flight count drops to zero after `closed`.
    stream: usize,
    input: Vec<f32>,
    output: *mut f32,
    gains: [f32; 2],
    samples: usize,
    convolve: bool,
    /// The `submitted` value this command published.
    ticket: u32,
}

// `stream` and `output` stay valid until the stream's in-flight count is
// zero, which `XDspDeactivate` waits for before freeing them.
unsafe impl Send for DspJob {}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    convolution: Option<ConvolutionState>,
    /// Commands accepted and not yet finished.
    inflight: AtomicU32,
    closed: AtomicBool,
    gate: Mutex<()>,
    idle: Condvar,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connecting"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
        jobs: Mutex::new(DspJobs {
            queue: VecDeque::new(),
            stop: false,
        }),
        wake: Condvar::new(),
        off_mixer: AtomicBool::new(false),
        worker: Mutex::new(None),
    });
    // SAFETY: checked non-null. The worker is joined in `XDspDisconnect`.
    let dsp = Box::into_raw(dsp);
    if super::audio::audio_async() {
        let worker_dsp = dsp as usize;
        let spawned = std::thread::Builder::new()
            .name("larp DSP convolution".into())
            .spawn(move || {
                #[cfg(windows)]
                unsafe {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                    };
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
                }
                // SAFETY: joined before `dsp` is freed.
                let dsp = worker_dsp as *const Dsp;
                unsafe { (*dsp).worker_loop() };
            });
        match spawned {
            Ok(thread) => {
                // SAFETY: the connection just made above.
                unsafe {
                    (*dsp).off_mixer.store(true, Ordering::Release);
                    *(*dsp).worker.lock().unwrap_or_else(|e| e.into_inner()) = Some(thread);
                }
            }
            Err(error) => {
                tracing::error!(%error, "audio DSP: worker did not start; convolution stays on the mixer thread");
            }
        }
    }
    // SAFETY: the connection just made above.
    let off_mixer = unsafe { (*dsp).off_mixer.load(Ordering::Acquire) };
    super::audio::set_dsp_worker(off_mixer);
    tracing::info!(off_mixer, max_streams, ir_seconds, reverb = reverb_enabled(), "audio DSP: convolution worker");
    unsafe { out.write(dsp) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    let dsp = unsafe { Box::from_raw(dsp) };
    {
        let mut jobs = dsp.jobs.lock().unwrap_or_else(|e| e.into_inner());
        jobs.stop = true;
        dsp.wake.notify_all();
    }
    if let Some(thread) = dsp.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = thread.join();
    }
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        convolution: ConvolutionState::from_desc(desc),
        inflight: AtomicU32::new(0),
        closed: AtomicBool::new(false),
        gate: Mutex::new(()),
        idle: Condvar::new(),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    {
        let mut gate = stream.gate.lock().unwrap_or_else(|e| e.into_inner());
        stream.closed.store(true, Ordering::Release);
        while stream.inflight.load(Ordering::Acquire) != 0 {
            gate = stream.idle.wait(gate).unwrap_or_else(|e| e.into_inner());
        }
    }
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

fn publish_submitted(status: &mut Status, ticket: *mut u32) -> u32 {
    // SAFETY: the title and the worker read these words from other threads.
    let next = unsafe { std::ptr::read_volatile(&status.submitted).wrapping_add(1) };
    unsafe { std::ptr::write_volatile(&mut status.submitted, next) };
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    next
}

fn publish_completed(status: &mut Status, ticket: u32) {
    // SAFETY: output bytes are written before this release, and the title
    // reads `completed` to know the block is ready.
    unsafe {
        std::ptr::write_volatile(&mut status.result, S_OK);
        fence(Ordering::Release);
        std::ptr::write_volatile(&mut status.completed, ticket);
    }
}

fn write_dsp_job(job: &DspJob) {
    let started = std::time::Instant::now();
    // SAFETY: `XDspDeactivate` waits until this job's stream has no in-flight
    // command left, so the stream is still allocated here. The synchronous
    // path calls this before returning to the title.
    let stream = unsafe { &mut *(job.stream as *mut Stream) };
    if !job.output.is_null() {
        if job.convolve
            && let Some(conv) = stream.convolution.as_mut()
        {
            let output = unsafe { std::slice::from_raw_parts_mut(job.output, BLOCK_SIZE) };
            if reverb_enabled() {
                conv.process(&job.input, output, job.gains);
            } else {
                dry_passthrough(&job.input, output, job.gains);
            }
        } else {
            unsafe { std::ptr::write_bytes(job.output, 0, job.samples) };
        }
    }
    publish_completed(&mut stream.status, job.ticket);
    if job.convolve {
        super::audio::note_dsp_convolve(started.elapsed());
    }
}

impl Dsp {
    fn worker_loop(&self) {
        loop {
            let job = {
                let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(job) = jobs.queue.pop_front() {
                        break job;
                    }
                    if jobs.stop {
                        return;
                    }
                    jobs = self.wake.wait(jobs).unwrap_or_else(|e| e.into_inner());
                }
            };
            write_dsp_job(&job);
            // SAFETY: the job's stream is still allocated; deactivate waits on this count.
            let stream = unsafe { &*(job.stream as *const Stream) };
            let _gate = stream.gate.lock().unwrap_or_else(|e| e.into_inner());
            stream.inflight.fetch_sub(1, Ordering::Release);
            stream.idle.notify_all();
        }
    }
}

/// Processes one block and publishes completion: mono 1024-sample convolution
/// runs on the CPU; unsupported modes write silence. With the worker running,
/// `completed` follows the output write instead of the return of this call.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    {
        let _gate = stream.gate.lock().unwrap_or_else(|e| e.into_inner());
        if stream.closed.load(Ordering::Acquire) {
            return E_INVALIDARG;
        }
    }
    let samples = (stream.frames * stream.channels) as usize;
    let convolve =
        stream.convolution.is_some() && !command.input.is_null() && !command.output.is_null();
    let input = if convolve {
        // SAFETY: one `BLOCK_SIZE` input block. Copied so the title can reuse it.
        unsafe { std::slice::from_raw_parts(command.input, BLOCK_SIZE).to_vec() }
    } else {
        Vec::new()
    };
    // SAFETY: the connection this stream was activated on.
    let off_mixer = unsafe { (*stream.dsp).off_mixer.load(Ordering::Acquire) };
    if off_mixer {
        let overlap = {
            let _gate = stream.gate.lock().unwrap_or_else(|e| e.into_inner());
            if stream.closed.load(Ordering::Acquire) {
                return E_INVALIDARG;
            }
            stream.inflight.fetch_add(1, Ordering::Release) > 0
        };
        let job = DspJob {
            stream: std::ptr::from_mut(stream) as usize,
            input,
            output: command.output,
            gains: command.gains,
            samples,
            convolve,
            ticket: publish_submitted(&mut stream.status, ticket),
        };
        // SAFETY: same connection, still alive.
        let dsp = unsafe { &*stream.dsp };
        let depth = {
            let mut jobs = dsp.jobs.lock().unwrap_or_else(|e| e.into_inner());
            jobs.queue.push_back(job);
            let depth = jobs.queue.len() as u32;
            dsp.wake.notify_one();
            depth
        };
        super::audio::note_dsp_submit(depth, overlap);
        return S_OK;
    }
    write_dsp_job(&DspJob {
        stream: std::ptr::from_mut(stream) as usize,
        input,
        output: command.output,
        gains: command.gains,
        samples,
        convolve,
        ticket: publish_submitted(&mut stream.status, ticket),
    });
    super::audio::note_dsp_submit(0, false);
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
fn wait_completed(status: &Status) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        // SAFETY: `completed` is published with a volatile write.
        let done = unsafe { std::ptr::read_volatile(&status.completed) };
        if done != 0 {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "dsp command did not complete"
        );
        std::thread::yield_now();
    }
}

#[cfg(test)]
pub(super) fn test_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
    StreamDesc {
        kind,
        options: 0,
        frames,
        channels,
        ir_floats: ir.len() as u32,
        ir: if ir.is_empty() {
            std::ptr::null()
        } else {
            ir.as_ptr()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::fft::{FFT_SIZE, IFFT_SCALE};
    use super::*;

    #[test]
    fn reverb_switch_defaults_on_and_accepts_off_values() {
        assert!(reverb_enabled_value(None));
        assert!(reverb_enabled_value(Some("1")));
        assert!(reverb_enabled_value(Some("true")));
        assert!(!reverb_enabled_value(Some("0")));
        assert!(!reverb_enabled_value(Some("off")));
        assert!(!reverb_enabled_value(Some(" false ")));
    }

    #[test]
    fn dry_bypass_preserves_input_and_gain_ramp() {
        let input = vec![1.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];
        dry_passthrough(&input, &mut output, [0.25, 0.75]);
        assert!((output[0] - 0.25).abs() < 1e-6);
        assert!((output[BLOCK_SIZE - 1] - (0.25 + 0.5 * 1023.0 / 1024.0)).abs() < 1e-6);
    }

    #[test]
    fn unsupported_modes_output_silence_and_publish_completion() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            dsp_mem.as_mut_ptr().cast(),
            dsp_mem.len() as u32,
            1,
            4,
            2,
            &mut dsp,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp.is_null());

        let dummy_ir = vec![1.0f32; FFT_SIZE];
        for (kind, frames, channels, ir) in [
            (CONVOLUTION, BLOCK_SIZE as u32, 2, &[][..]),
            (CONVOLUTION, 0x200, 1, dummy_ir.as_slice()),
            (2, BLOCK_SIZE as u32, 1, &[][..]),
        ] {
            let desc = test_desc(kind, frames, channels, ir);
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
            assert!(!status_ptr.is_null());
            assert!(!stream.is_null());

            let samples = (frames * channels) as usize;
            let input = vec![1.0f32; samples];
            let mut output = vec![1.0f32; samples + 16];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            // SAFETY: `status_ptr` is the stream's status until deactivation.
            wait_completed(unsafe { &*status_ptr });
            assert!(output[..samples].iter().all(|&s| s == 0.0));
            assert!(output[samples..].iter().all(|&s| s == 1.0));

            // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
            let status = unsafe { &*status_ptr };
            assert_eq!(status.submitted, 1);
            assert_eq!(status.completed, 1);
            assert_eq!(status.result, S_OK);

            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn active_mono_convolution_runs_through_submit_command() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                4,
                2,
                &mut dsp,
            ),
            S_OK
        );

        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];
        let cmd = Command {
            gains: [0.25, 0.75],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
        assert_eq!(ticket, 1);

        // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
        let status = unsafe { &*status_ptr };
        wait_completed(status);
        assert_eq!(
            (status.submitted, status.completed, status.result),
            (1, 1, S_OK)
        );

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected = 2.0
                * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                * IFFT_SCALE
                * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: {sample} vs {expected}"
            );
        }

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    /// Two queued blocks keep their own tickets, and deactivate returns
    /// after the worker has finished them instead of freeing the stream.
    #[test]
    fn queued_blocks_complete_in_ticket_order_and_deactivate_returns() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                dsp_mem.as_mut_ptr().cast(),
                dsp_mem.len() as u32,
                1,
                4,
                2,
                &mut dsp,
            ),
            S_OK
        );
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[0] = 1.0;
        let desc = test_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
        let input = vec![0.1f32; BLOCK_SIZE];
        let mut outputs = [vec![0.0f32; BLOCK_SIZE], vec![0.0f32; BLOCK_SIZE]];
        let mut tickets = [0u32; 2];
        for i in 0..2 {
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: outputs[i].as_mut_ptr(),
                reserved: 0,
            };
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut tickets[i]), S_OK);
        }
        assert_eq!(tickets, [1, 2]);
        // SAFETY: status lives until deactivate. Sampled only before that call.
        let status = unsafe { &*status_ptr };
        let submitted = unsafe { std::ptr::read_volatile(&status.submitted) };
        let completed = unsafe { std::ptr::read_volatile(&status.completed) };
        assert_eq!(submitted, 2);
        assert!(completed <= submitted, "completed {completed} passed submitted {submitted}");
        let (tx, rx) = std::sync::mpsc::channel();
        let stream_bits = stream as usize;
        std::thread::spawn(move || {
            assert_eq!(XDspDeactivate(stream_bits as *mut Stream), S_OK);
            let _ = tx.send(());
        });
        rx.recv_timeout(std::time::Duration::from_secs(2))
            .expect("deactivate hung while a convolution was in flight");
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}

/// Sizes and offsets matching GDK `xdspaudio.h`.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(StreamDesc, 28, {
            kind: 0,
            options: 4,
            frames: 8,
            channels: 12,
            ir_floats: 16,
            ir: 20,
        });
        assert_layout!(Status, 16, {
            submitted: 0,
            completed: 4,
            reserved: 8,
            result: 12,
        });
        assert_layout!(Command, 32, {
            gains: 0,
            input: 8,
            output: 16,
            reserved: 24,
        });
    }
}
