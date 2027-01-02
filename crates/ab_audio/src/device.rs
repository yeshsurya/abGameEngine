//! Cross-platform real-time audio output stream:
//! - Desktop (Windows / macOS / Linux): `cpal` native low-latency stream (WASAPI / CoreAudio / ALSA)
//! - WebAssembly: `web-sys` `AudioContext` chunk scheduler with automatic user-gesture resume
//! - Android: zero-build-script dynamic `libaaudio.so` native `AAudioStream` callback
//! - Headless / tests: deterministic off-device rendering directly from [`AudioEngine`].

use std::sync::{Arc, Mutex};

use crate::stage::SoundStage;

/// Shared handle to a [`SoundStage`] and its optional live hardware output stream.
pub struct AudioEngine {
    stage: Arc<Mutex<SoundStage>>,
    #[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
    _stream: Option<cpal::Stream>,
    #[cfg(target_arch = "wasm32")]
    web: Option<WebAudioDriver>,
    #[cfg(target_os = "android")]
    _android: Option<AndroidAAudioDriver>,
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new_headless(48_000.0)
    }
}

impl AudioEngine {
    /// Creates a deterministic headless engine without opening hardware audio (for tests and `capture_frame`).
    pub fn new_headless(sample_rate: f32) -> Self {
        Self {
            stage: Arc::new(Mutex::new(SoundStage::new(sample_rate))),
            #[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
            _stream: None,
            #[cfg(target_arch = "wasm32")]
            web: None,
            #[cfg(target_os = "android")]
            _android: None,
        }
    }

    /// Opens the platform's default real-time audio output stream, falling back cleanly to headless
    /// mode if the machine has no audio device (e.g. headless CI servers).
    pub fn new_live() -> Self {
        let stage = Arc::new(Mutex::new(SoundStage::new(48_000.0)));

        #[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
        {
            let stream = start_desktop_stream(stage.clone());
            return Self { stage, _stream: stream };
        }

        #[cfg(target_arch = "wasm32")]
        {
            let web = WebAudioDriver::new(&stage);
            return Self { stage, web };
        }

        #[cfg(target_os = "android")]
        {
            let android = AndroidAAudioDriver::new(stage.clone());
            return Self { stage, _android: android };
        }
    }

    /// Runs `f` with exclusive access to the [`SoundStage`].
    pub fn with_stage<R>(&self, f: impl FnOnce(&mut SoundStage) -> R) -> R {
        let mut guard = self.stage.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }

    /// Called once per frame by `ab_platform` (resumes WebAudio after user gesture and tops up WebAudio buffers).
    pub fn pump(&mut self, user_interacted: bool) {
        #[cfg(target_arch = "wasm32")]
        {
            if self.web.is_none() && user_interacted {
                self.web = WebAudioDriver::new(&self.stage);
            }
            if let Some(web) = &mut self.web {
                web.pump(&self.stage, user_interacted);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = user_interacted;
        }
    }

    /// Renders `stereo_frames` stereo pairs (`2 * stereo_frames` floats) directly in headless mode.
    pub fn render_headless(&self, stereo_frames: usize) -> Vec<f32> {
        let mut buf = vec![0.0_f32; stereo_frames * 2];
        self.with_stage(|s| s.render_stereo(&mut buf));
        buf
    }
}

// ============================================================================
// Desktop Backend (`cpal`: Windows WASAPI, macOS CoreAudio, Linux ALSA/Pulse)
// ============================================================================
#[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
fn start_desktop_stream(stage: Arc<Mutex<SoundStage>>) -> Option<cpal::Stream> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let supported = device.default_output_config().ok()?;
    let sample_format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let channels = config.channels.max(1) as usize;
    let sr = config.sample_rate.0 as f32;

    if let Ok(mut guard) = stage.lock() {
        guard.set_sample_rate(sr);
    }

    let err_fn = |err| log::warn!("ab_audio stream warning: {err}");
    let mut scratch = Vec::<f32>::with_capacity(2048);

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device
            .build_output_stream(
                &config,
                move |data: &mut [f32], _| {
                    fill_channels(data, channels, &stage, &mut scratch, |x| x);
                },
                err_fn,
                None,
            )
            .ok()?,
        cpal::SampleFormat::I16 => device
            .build_output_stream(
                &config,
                move |data: &mut [i16], _| {
                    fill_channels(data, channels, &stage, &mut scratch, |x| {
                        (x.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
                    });
                },
                err_fn,
                None,
            )
            .ok()?,
        cpal::SampleFormat::U16 => device
            .build_output_stream(
                &config,
                move |data: &mut [u16], _| {
                    fill_channels(data, channels, &stage, &mut scratch, |x| {
                        ((x.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16
                    });
                },
                err_fn,
                None,
            )
            .ok()?,
        _ => return None,
    };

    if let Err(e) = stream.play() {
        log::warn!("ab_audio failed to start output stream: {e}");
        return None;
    }
    log::info!("ab_audio desktop stream active ({} Hz, {} ch)", sr as u32, channels);
    Some(stream)
}

#[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
fn fill_channels<T: Copy>(
    out: &mut [T],
    channels: usize,
    stage: &Arc<Mutex<SoundStage>>,
    scratch: &mut Vec<f32>,
    convert: impl Fn(f32) -> T,
) {
    let frames = out.len() / channels;
    scratch.resize(frames * 2, 0.0);
    if let Ok(mut guard) = stage.try_lock() {
        guard.render_stereo(scratch);
    } else {
        scratch.fill(0.0);
    }
    for f in 0..frames {
        let l = scratch[2 * f];
        let r = scratch[2 * f + 1];
        let base = f * channels;
        if channels == 1 {
            out[base] = convert(0.5 * (l + r));
        } else {
            out[base] = convert(l);
            out[base + 1] = convert(r);
            let zero = convert(0.0);
            for c in 2..channels {
                out[base + c] = zero;
            }
        }
    }
}

// ============================================================================
// WebAssembly Backend (`web-sys` WebAudio scheduled chunk queue)
// ============================================================================
#[cfg(target_arch = "wasm32")]
struct WebAudioDriver {
    ctx: web_sys::AudioContext,
    scheduled_until: f64,
    left_buf: Vec<f32>,
    right_buf: Vec<f32>,
    interleaved: Vec<f32>,
}

#[cfg(target_arch = "wasm32")]
impl WebAudioDriver {
    fn new(stage: &Arc<Mutex<SoundStage>>) -> Option<Self> {
        let ctx = web_sys::AudioContext::new().ok()?;
        let sr = ctx.sample_rate();
        if let Ok(mut guard) = stage.lock() {
            guard.set_sample_rate(sr);
        }
        Some(Self {
            ctx,
            scheduled_until: 0.0,
            left_buf: Vec::new(),
            right_buf: Vec::new(),
            interleaved: Vec::new(),
        })
    }

    fn pump(&mut self, stage: &Arc<Mutex<SoundStage>>, user_interacted: bool) {
        if user_interacted && self.ctx.state() == web_sys::AudioContextState::Suspended {
            let _ = self.ctx.resume();
        }
        if self.ctx.state() != web_sys::AudioContextState::Running {
            return;
        }
        let sr = self.ctx.sample_rate() as f64;
        let now = self.ctx.current_time();
        if self.scheduled_until < now + 0.005 {
            self.scheduled_until = now + 0.012;
        }
        // Keep ~75 ms queued ahead in 25 ms AudioBuffer blocks so frame jitter never starves audio.
        let chunk_frames = ((0.025 * sr) as usize).max(256);
        while self.scheduled_until < now + 0.075 {
            self.interleaved.resize(chunk_frames * 2, 0.0);
            if let Ok(mut guard) = stage.lock() {
                guard.render_stereo(&mut self.interleaved);
            }
            self.left_buf.resize(chunk_frames, 0.0);
            self.right_buf.resize(chunk_frames, 0.0);
            for i in 0..chunk_frames {
                self.left_buf[i] = self.interleaved[2 * i];
                self.right_buf[i] = self.interleaved[2 * i + 1];
            }
            let Ok(buffer) = self.ctx.create_buffer(2, chunk_frames as u32, sr as f32) else {
                break;
            };
            let _ = buffer.copy_to_channel(&self.left_buf, 0);
            let _ = buffer.copy_to_channel(&self.right_buf, 1);
            if let Ok(node) = self.ctx.create_buffer_source() {
                node.set_buffer(Some(&buffer));
                let _ = node.connect_with_audio_node(&self.ctx.destination());
                let _ = node.start_with_when(self.scheduled_until);
            }
            self.scheduled_until += chunk_frames as f64 / sr;
        }
    }
}

// ============================================================================
// Android Backend (Dynamic `libaaudio.so` loader — zero NDK build-script deps)
// ============================================================================
#[cfg(target_os = "android")]
struct AndroidAAudioDriver {
    stream: *mut core::ffi::c_void,
    close_fn: unsafe extern "C" fn(*mut core::ffi::c_void) -> i32,
    stop_fn: unsafe extern "C" fn(*mut core::ffi::c_void) -> i32,
    user_data: *mut Arc<Mutex<SoundStage>>,
}

#[cfg(target_os = "android")]
unsafe impl Send for AndroidAAudioDriver {}

#[cfg(target_os = "android")]
impl AndroidAAudioDriver {
    fn new(stage: Arc<Mutex<SoundStage>>) -> Option<Self> {
        use core::ffi::{c_char, c_int, c_void};

        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }

        type CreateBuilderFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
        type BuilderSetIntFn = unsafe extern "C" fn(*mut c_void, i32);
        type DataCallback = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32) -> i32;
        type BuilderSetCbFn = unsafe extern "C" fn(*mut c_void, DataCallback, *mut c_void);
        type BuilderOpenFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
        type StreamOpFn = unsafe extern "C" fn(*mut c_void) -> i32;

        unsafe extern "C" fn aaudio_callback(
            _stream: *mut core::ffi::c_void,
            user_data: *mut core::ffi::c_void,
            audio_data: *mut core::ffi::c_void,
            num_frames: i32,
        ) -> i32 {
            if user_data.is_null() || audio_data.is_null() || num_frames <= 0 {
                return 0;
            }
            let slice = unsafe {
                core::slice::from_raw_parts_mut(audio_data.cast::<f32>(), (num_frames as usize) * 2)
            };
            let stage = unsafe { &*(user_data.cast::<Arc<Mutex<SoundStage>>>()) };
            if let Ok(mut guard) = stage.try_lock() {
                guard.render_stereo(slice);
            } else {
                slice.fill(0.0);
            }
            0 // AAUDIO_CALLBACK_RESULT_CONTINUE
        }

        unsafe {
            let lib = dlopen(c"libaaudio.so".as_ptr(), 1 /* RTLD_LAZY */);
            if lib.is_null() {
                log::info!("ab_audio: libaaudio.so unavailable on this Android API level");
                return None;
            }
            let sym = |name: &core::ffi::CStr| -> Option<*mut c_void> {
                let p = dlsym(lib, name.as_ptr());
                (!p.is_null()).then_some(p)
            };

            let create_builder: CreateBuilderFn = core::mem::transmute(sym(c"AAudio_createStreamBuilder")?);
            let set_format: BuilderSetIntFn = core::mem::transmute(sym(c"AAudioStreamBuilder_setFormat")?);
            let set_channels: BuilderSetIntFn = core::mem::transmute(sym(c"AAudioStreamBuilder_setChannelCount")?);
            let set_perf: BuilderSetIntFn = core::mem::transmute(sym(c"AAudioStreamBuilder_setPerformanceMode")?);
            let set_cb: BuilderSetCbFn = core::mem::transmute(sym(c"AAudioStreamBuilder_setDataCallback")?);
            let open_stream: BuilderOpenFn = core::mem::transmute(sym(c"AAudioStreamBuilder_openStream")?);
            let delete_builder: StreamOpFn = core::mem::transmute(sym(c"AAudioStreamBuilder_delete")?);
            let get_rate: StreamOpFn = core::mem::transmute(sym(c"AAudioStream_getSampleRate")?);
            let request_start: StreamOpFn = core::mem::transmute(sym(c"AAudioStream_requestStart")?);
            let stop_fn: StreamOpFn = core::mem::transmute(sym(c"AAudioStream_requestStop")?);
            let close_fn: StreamOpFn = core::mem::transmute(sym(c"AAudioStream_close")?);

            let mut builder = core::ptr::null_mut();
            if create_builder(&mut builder) != 0 || builder.is_null() {
                return None;
            }
            set_format(builder, 2 /* AAUDIO_FORMAT_PCM_FLOAT */);
            set_channels(builder, 2);
            set_perf(builder, 12 /* AAUDIO_PERFORMANCE_MODE_LOW_LATENCY */);

            let user_data = Box::into_raw(Box::new(stage.clone()));
            set_cb(builder, aaudio_callback, user_data.cast());

            let mut stream = core::ptr::null_mut();
            let opened = open_stream(builder, &mut stream);
            let _ = delete_builder(builder);
            if opened != 0 || stream.is_null() {
                drop(Box::from_raw(user_data));
                return None;
            }

            let sr = get_rate(stream);
            if sr > 0 {
                if let Ok(mut guard) = stage.lock() {
                    guard.set_sample_rate(sr as f32);
                }
            }
            if request_start(stream) != 0 {
                let _ = close_fn(stream);
                drop(Box::from_raw(user_data));
                return None;
            }
            log::info!("ab_audio Android AAudio stream active ({sr} Hz)");
            Some(Self { stream, close_fn, stop_fn, user_data })
        }
    }
}

#[cfg(target_os = "android")]
impl Drop for AndroidAAudioDriver {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                let _ = (self.stop_fn)(self.stream);
                let _ = (self.close_fn)(self.stream);
            }
            if !self.user_data.is_null() {
                drop(Box::from_raw(self.user_data));
            }
        }
    }
}
