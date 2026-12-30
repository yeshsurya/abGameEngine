//! Cross-platform application lifecycle & fixed-timestep runner for Desktop, Web, and Android.

use std::sync::Arc;

use ab_ecs::{DrawItem, Scene};
use ab_input::{InputState, KeyCode, PointerButton};
use ab_math::{Camera3D, Vec2};
use ab_render::Renderer;
use web_time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode as WinitKey, PhysicalKey};
use winit::window::{Window, WindowId};

#[cfg(target_os = "android")]
pub use android_activity::AndroidApp;

/// Configuration passed when launching an `abGameEngine` application.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub clear_color: [f64; 4],
    pub fixed_hz: f32,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            title: "abGameEngine".to_string(),
            width: 1280,
            height: 720,
            clear_color: [0.06, 0.08, 0.13, 1.0],
            fixed_hz: 60.0,
        }
    }
}

/// Shared runtime state exposed to every [`Game`] callback.
pub struct AppContext {
    pub scene: Scene,
    pub camera: Camera3D,
    pub input: InputState,
    /// Per-frame instanced draw items (e.g. particle systems) appended without ECS overhead.
    pub frame_draw_items: Vec<DrawItem>,
    pub viewport: (u32, u32),
    pub elapsed: f32,
    pub frame_count: u64,
}

impl AppContext {
    fn new(width: u32, height: u32) -> Self {
        let mut camera = Camera3D::default();
        camera.aspect = width.max(1) as f32 / height.max(1) as f32;
        Self {
            scene: Scene::new(),
            camera,
            input: InputState::new(),
            frame_draw_items: Vec::new(),
            viewport: (width, height),
            elapsed: 0.0,
            frame_count: 0,
        }
    }
}

/// Trait implemented by every game built on `abGameEngine`.
pub trait Game {
    fn init(&mut self, ctx: &mut AppContext);
    fn fixed_update(&mut self, _ctx: &mut AppContext, _dt: f32) {}
    fn update(&mut self, ctx: &mut AppContext, dt: f32);
    fn on_pause(&mut self) {}
    fn on_resume(&mut self) {}
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
enum UserEvent {
    RendererReady(Box<Renderer>),
}

struct AppRunner<G: Game> {
    config: AppConfig,
    game: G,
    ctx: AppContext,
    initialized: bool,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    proxy: EventLoopProxy<UserEvent>,
    last_frame: Instant,
    accumulator: f32,
}

impl<G: Game> AppRunner<G> {
    fn new(config: AppConfig, game: G, proxy: EventLoopProxy<UserEvent>) -> Self {
        let ctx = AppContext::new(config.width, config.height);
        Self {
            config,
            game,
            ctx,
            initialized: false,
            window: None,
            renderer: None,
            proxy,
            last_frame: Instant::now(),
            accumulator: 0.0,
        }
    }

    fn tick_and_render(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;

        let fixed_dt = 1.0 / self.config.fixed_hz.max(1.0);
        self.accumulator += dt;
        let mut substeps = 0;
        while self.accumulator >= fixed_dt && substeps < 5 {
            self.game.fixed_update(&mut self.ctx, fixed_dt);
            self.accumulator -= fixed_dt;
            substeps += 1;
        }

        self.ctx.elapsed += dt;
        self.ctx.frame_count += 1;
        self.game.update(&mut self.ctx, dt);

        if let Some(renderer) = self.renderer.as_mut() {
            let mut draw_items = self.ctx.scene.collect_draw_items();
            draw_items.append(&mut self.ctx.frame_draw_items);
            match renderer.render(&self.ctx.camera, &draw_items) {
                Ok(()) => {}
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                    let (w, h) = renderer.size();
                    renderer.resize(w, h);
                }
                Err(wgpu::SurfaceError::OutOfMemory) => {
                    log::error!("GPU out of memory");
                }
                Err(e) => log::warn!("Surface render error: {e:?}"),
            }
        }

        self.ctx.input.end_frame();
    }
}

impl<G: Game + 'static> ApplicationHandler<UserEvent> for AppRunner<G> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            self.game.on_resume();
            return;
        }

        #[allow(unused_mut)]
        let mut attrs = Window::default_attributes()
            .with_title(self.config.title.clone())
            .with_inner_size(LogicalSize::new(self.config.width, self.config.height));

        #[cfg(target_arch = "wasm32")]
        {
            use wasm_bindgen::JsCast;
            use winit::platform::web::WindowAttributesExtWebSys;

            if let Some(win) = web_sys::window() {
                if let Some(doc) = win.document() {
                    if let Some(canvas) = doc
                        .get_element_by_id("ab-canvas")
                        .and_then(|el| el.dyn_into::<web_sys::HtmlCanvasElement>().ok())
                    {
                        attrs = attrs.with_canvas(Some(canvas));
                    }
                }
            }
        }

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create window"),
        );

        #[cfg(target_arch = "wasm32")]
        {
            use winit::platform::web::WindowExtWebSys;
            if let Some(canvas) = window.canvas() {
                if web_sys::window()
                    .and_then(|w| w.document())
                    .and_then(|d| d.get_element_by_id("ab-canvas"))
                    .is_none()
                {
                    if let Some(body) = web_sys::window()
                        .and_then(|w| w.document())
                        .and_then(|d| d.body())
                    {
                        let _ = body.append_child(&canvas);
                    }
                }
            }
        }

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);
        self.ctx.viewport = (width, height);
        self.ctx.camera.aspect = width as f32 / height as f32;

        if !self.initialized {
            self.game.init(&mut self.ctx);
            self.initialized = true;
        }

        self.window = Some(window.clone());
        let clear = self.config.clear_color;

        #[cfg(target_arch = "wasm32")]
        {
            let proxy = self.proxy.clone();
            wasm_bindgen_futures::spawn_local(async move {
                match Renderer::new(window, width, height, clear).await {
                    Ok(renderer) => {
                        let _ = proxy.send_event(UserEvent::RendererReady(Box::new(renderer)));
                    }
                    Err(e) => log::error!("Renderer init failed: {e}"),
                }
            });
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = &self.proxy;
            match pollster::block_on(Renderer::new(window, width, height, clear)) {
                Ok(renderer) => {
                    self.renderer = Some(renderer);
                }
                Err(e) => log::error!("Renderer init failed: {e}"),
            }
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        self.game.on_pause();
        #[cfg(target_os = "android")]
        {
            // Release GPU surface on Android backgrounding; recreated cleanly on resume.
            self.renderer = None;
            self.window = None;
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::RendererReady(renderer) => {
                let (w, h) = renderer.size();
                self.ctx.viewport = (w, h);
                self.ctx.camera.aspect = w.max(1) as f32 / h.max(1) as f32;
                self.renderer = Some(*renderer);
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                let w = new_size.width.max(1);
                let h = new_size.height.max(1);
                self.ctx.viewport = (w, h);
                self.ctx.camera.aspect = w as f32 / h as f32;
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(w, h);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if let Some(mapped) = map_key(code) {
                        self.ctx
                            .input
                            .set_key(mapped, event.state == ElementState::Pressed);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let mapped = match button {
                    MouseButton::Left => Some(PointerButton::Left),
                    MouseButton::Right => Some(PointerButton::Right),
                    MouseButton::Middle => Some(PointerButton::Middle),
                    _ => None,
                };
                if let Some(btn) = mapped {
                    self.ctx
                        .input
                        .set_pointer_button(btn, state == ElementState::Pressed);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.ctx
                    .input
                    .set_pointer_position(Vec2::new(position.x as f32, position.y as f32));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.02,
                };
                self.ctx.input.add_scroll(scroll);
            }
            WindowEvent::Touch(touch) => {
                let pos = Vec2::new(touch.location.x as f32, touch.location.y as f32);
                match touch.phase {
                    TouchPhase::Started => self.ctx.input.touch_start(touch.id, pos),
                    TouchPhase::Moved => self.ctx.input.touch_move(touch.id, pos),
                    TouchPhase::Ended | TouchPhase::Cancelled => {
                        self.ctx.input.touch_end(touch.id, pos)
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.tick_and_render();
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

fn map_key(code: WinitKey) -> Option<KeyCode> {
    match code {
        WinitKey::KeyW => Some(KeyCode::W),
        WinitKey::KeyA => Some(KeyCode::A),
        WinitKey::KeyS => Some(KeyCode::S),
        WinitKey::KeyD => Some(KeyCode::D),
        WinitKey::KeyQ => Some(KeyCode::Q),
        WinitKey::KeyE => Some(KeyCode::E),
        WinitKey::KeyR => Some(KeyCode::R),
        WinitKey::ArrowUp => Some(KeyCode::Up),
        WinitKey::ArrowDown => Some(KeyCode::Down),
        WinitKey::ArrowLeft => Some(KeyCode::Left),
        WinitKey::ArrowRight => Some(KeyCode::Right),
        WinitKey::Space => Some(KeyCode::Space),
        WinitKey::Enter => Some(KeyCode::Enter),
        WinitKey::Escape => Some(KeyCode::Escape),
        WinitKey::ShiftLeft | WinitKey::ShiftRight => Some(KeyCode::Shift),
        WinitKey::Tab => Some(KeyCode::Tab),
        WinitKey::Digit1 => Some(KeyCode::Key1),
        WinitKey::Digit2 => Some(KeyCode::Key2),
        WinitKey::Digit3 => Some(KeyCode::Key3),
        _ => None,
    }
}

fn init_logging() {
    #[cfg(target_arch = "wasm32")]
    {
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Info);
    }
    #[cfg(target_os = "android")]
    {
        android_logger::init_once(
            android_logger::Config::default()
                .with_max_level(log::LevelFilter::Info)
                .with_tag("abGameEngine"),
        );
    }
    #[cfg(all(not(target_arch = "wasm32"), not(target_os = "android")))]
    {
        let _ = env_logger::Builder::from_env(
            env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn"),
        )
        .try_init();
    }
}

/// Runs the game on Desktop (Windows/macOS/Linux) or WebAssembly.
#[cfg(not(target_os = "android"))]
pub fn run_app<G: Game + 'static>(config: AppConfig, game: G) {
    init_logging();
    let event_loop = EventLoop::<UserEvent>::with_user_event()
        .build()
        .expect("Failed to create event loop");
    let proxy = event_loop.create_proxy();
    #[allow(unused_mut)]
    let mut runner = AppRunner::new(config, game, proxy);

    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::EventLoopExtWebSys;
        event_loop.spawn_app(runner);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = event_loop.run_app(&mut runner);
    }
}

/// Runs the game inside Android's `GameActivity` native entrypoint.
#[cfg(target_os = "android")]
pub fn run_android_app<G: Game + 'static>(android_app: AndroidApp, config: AppConfig, game: G) {
    use winit::platform::android::EventLoopBuilderExtAndroid;

    init_logging();
    let event_loop = EventLoop::<UserEvent>::with_user_event()
        .with_android_app(android_app)
        .build()
        .expect("Failed to create Android event loop");
    let proxy = event_loop.create_proxy();
    #[allow(unused_mut)]
    let mut runner = AppRunner::new(config, game, proxy);
    let _ = event_loop.run_app(&mut runner);
}
