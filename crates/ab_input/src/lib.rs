//! Unified cross-platform input state (Desktop keyboard/mouse + Mobile/Web multi-touch).

use ab_math::Vec2;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyCode {
    W,
    A,
    S,
    D,
    Q,
    E,
    R,
    P,
    B,
    M,
    Up,
    Down,
    Left,
    Right,
    Space,
    Enter,
    Escape,
    Shift,
    Tab,
    Key1,
    Key2,
    Key3,
    Key4,
    Key5,
    Key6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointerButton {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, Copy)]
pub struct TouchPoint {
    pub id: u64,
    pub position: Vec2,
    pub start_position: Vec2,
    pub delta: Vec2,
}

/// Frame-synchronized input snapshot accessible from game logic.
#[derive(Debug, Default)]
pub struct InputState {
    keys_down: HashSet<KeyCode>,
    keys_just_pressed: HashSet<KeyCode>,
    buttons_down: HashSet<PointerButton>,
    buttons_just_pressed: HashSet<PointerButton>,
    pointer_pos: Vec2,
    pointer_delta: Vec2,
    scroll_delta: f32,
    touches: HashMap<u64, TouchPoint>,
    tapped_this_frame: bool,
}

impl InputState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets per-frame transient flags (`just_pressed`, deltas, taps).
    pub fn end_frame(&mut self) {
        self.keys_just_pressed.clear();
        self.buttons_just_pressed.clear();
        self.pointer_delta = Vec2::ZERO;
        self.scroll_delta = 0.0;
        self.tapped_this_frame = false;
        for touch in self.touches.values_mut() {
            touch.delta = Vec2::ZERO;
        }
    }

    // --- Event ingestion (called by ab_platform) ---

    pub fn set_key(&mut self, key: KeyCode, pressed: bool) {
        if pressed {
            if self.keys_down.insert(key) {
                self.keys_just_pressed.insert(key);
            }
        } else {
            self.keys_down.remove(&key);
        }
    }

    pub fn set_pointer_button(&mut self, button: PointerButton, pressed: bool) {
        if pressed {
            if self.buttons_down.insert(button) {
                self.buttons_just_pressed.insert(button);
            }
        } else {
            self.buttons_down.remove(&button);
        }
    }

    pub fn set_pointer_position(&mut self, pos: Vec2) {
        let delta = pos - self.pointer_pos;
        self.pointer_pos = pos;
        self.pointer_delta += delta;
    }

    pub fn add_scroll(&mut self, delta: f32) {
        self.scroll_delta += delta;
    }

    pub fn touch_start(&mut self, id: u64, pos: Vec2) {
        self.touches.insert(
            id,
            TouchPoint {
                id,
                position: pos,
                start_position: pos,
                delta: Vec2::ZERO,
            },
        );
    }

    pub fn touch_move(&mut self, id: u64, pos: Vec2) {
        if let Some(t) = self.touches.get_mut(&id) {
            t.delta += pos - t.position;
            t.position = pos;
        }
    }

    pub fn touch_end(&mut self, id: u64, pos: Vec2) {
        if let Some(t) = self.touches.remove(&id) {
            // Treat short, minimal-movement touch releases as a tap.
            if (pos - t.start_position).length() < 18.0 {
                self.tapped_this_frame = true;
            }
        }
    }

    // --- Query API (called by Game code) ---

    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.keys_down.contains(&key)
    }

    pub fn is_key_just_pressed(&self, key: KeyCode) -> bool {
        self.keys_just_pressed.contains(&key)
    }

    pub fn is_pointer_down(&self, button: PointerButton) -> bool {
        self.buttons_down.contains(&button)
    }

    pub fn is_pointer_just_pressed(&self, button: PointerButton) -> bool {
        self.buttons_just_pressed.contains(&button)
    }

    pub fn pointer_position(&self) -> Vec2 {
        self.pointer_pos
    }

    pub fn scroll_delta(&self) -> f32 {
        self.scroll_delta
    }

    pub fn touches(&self) -> impl Iterator<Item = &TouchPoint> {
        self.touches.values()
    }

    /// Unified drag delta: returns mouse drag when Left button is held, or single-finger touch drag.
    pub fn primary_drag_delta(&self) -> Vec2 {
        if self.touches.len() == 1 {
            if let Some(touch) = self.touches.values().next() {
                return touch.delta;
            }
        }
        if self.is_pointer_down(PointerButton::Left) {
            return self.pointer_delta;
        }
        Vec2::ZERO
    }

    /// True if any key, pointer button, or touch happened this frame (used to unlock WebAudio).
    pub fn any_interaction(&self) -> bool {
        !self.keys_just_pressed.is_empty()
            || !self.buttons_just_pressed.is_empty()
            || self.tapped_this_frame
            || !self.touches.is_empty()
    }

    /// Unified primary action trigger (Spacebar, quick touch tap, or Right click).
    pub fn primary_action_triggered(&self) -> bool {
        self.is_key_just_pressed(KeyCode::Space) || self.tapped_this_frame
    }

    /// Normalized 2D movement vector from WASD or Arrow keys.
    pub fn movement_axis_2d(&self) -> Vec2 {
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        if self.is_key_down(KeyCode::D) || self.is_key_down(KeyCode::Right) {
            x += 1.0;
        }
        if self.is_key_down(KeyCode::A) || self.is_key_down(KeyCode::Left) {
            x -= 1.0;
        }
        if self.is_key_down(KeyCode::W) || self.is_key_down(KeyCode::Up) {
            y += 1.0;
        }
        if self.is_key_down(KeyCode::S) || self.is_key_down(KeyCode::Down) {
            y -= 1.0;
        }
        Vec2::new(x, y).normalize_or_zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn touch_tap_detection() {
        let mut input = InputState::new();
        input.touch_start(1, Vec2::new(100.0, 100.0));
        input.touch_end(1, Vec2::new(104.0, 102.0));
        assert!(input.primary_action_triggered());
        input.end_frame();
        assert!(!input.primary_action_triggered());
    }

    #[test]
    fn touch_drag_delta() {
        let mut input = InputState::new();
        input.touch_start(7, Vec2::new(10.0, 20.0));
        input.touch_move(7, Vec2::new(25.0, 15.0));
        assert_eq!(input.primary_drag_delta(), Vec2::new(15.0, -5.0));
    }
}
