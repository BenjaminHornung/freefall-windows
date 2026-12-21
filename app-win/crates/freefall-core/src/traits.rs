use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::commands::ParsedCommand;
use crate::mapping::{DisplayMapping, VirtualDesktopBounds};
use crate::protocol::{AxElement, DisplayInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Rgba,
    Bgra,
}

#[derive(Debug, Clone)]
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub pixels: Vec<u8>,
    pub display_id: u32,
    pub scale: f64,
    pub region: Option<[i32; 4]>,
    pub windows: Option<Vec<[i32; 4]>>,
    pub os_changed_rect: Option<[i32; 4]>,
}

#[derive(Debug, Clone)]
pub enum CaptureTick {
    Frame(RawFrame),
    Unchanged,
}

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub jpeg: Vec<u8>,
    pub display_id: u32,
    pub scale: f64,
    pub region: Option<[i32; 4]>,
    pub windows: Option<Vec<[i32; 4]>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowSummary {
    pub id: u64,
    pub pid: u32,
    pub exe: String,
    pub title: String,
    pub rect: [i32; 4],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxSnapshot {
    pub windows: Vec<[i32; 4]>,
    pub frame: Option<[i32; 2]>,
    pub elements: Vec<AxElement>,
    #[serde(default)]
    pub state_id: Option<String>,
    #[serde(default)]
    pub root_hwnd: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AxActOutcome {
    pub readback: Option<String>,
    pub stale_state: bool,
}

pub trait Capturer: Send + Sync {
    fn displays(&self) -> Result<Vec<DisplayInfo>>;
    fn virtual_desktop(&self) -> Result<VirtualDesktopBounds>;
    fn capture(&mut self, display_id: u32, target_app: Option<&str>) -> Result<CapturedFrame>;
    fn capture_raw(&mut self, display_id: u32, target_app: Option<&str>) -> Result<RawFrame> {
        let frame = self.capture(display_id, target_app)?;
        Ok(RawFrame {
            width: frame.width,
            height: frame.height,
            format: PixelFormat::Rgba,
            pixels: frame.rgba,
            display_id: frame.display_id,
            scale: frame.scale,
            region: frame.region,
            windows: frame.windows,
            os_changed_rect: None,
        })
    }
    fn capture_raw_tick(&mut self, display_id: u32, target_app: Option<&str>) -> Result<CaptureTick> {
        Ok(CaptureTick::Frame(self.capture_raw(display_id, target_app)?))
    }
}

pub trait InputActuator: Send + Sync {
    fn execute_drive(&mut self, cmd: &ParsedCommand, mapping: &DisplayMapping, desktop: VirtualDesktopBounds) -> Result<()>;
    fn release_all(&mut self, keys: &[String], buttons: &[crate::commands::MouseButton]) -> Result<()>;
}

pub trait BackgroundActuator: Send + Sync {
    fn execute_background(&mut self, cmd: &ParsedCommand, target_app: &str, mapping: &DisplayMapping) -> Result<()>;
}

pub trait AxProvider: Send + Sync {
    fn query(&self, target_app: Option<&str>) -> Result<AxSnapshot>;
    fn act_element(&self, _id: &str, _action: &str, _value: Option<&str>) -> Result<()> {
        anyhow::bail!("act_element not supported on this AxProvider")
    }
    fn act_element_with_state(
        &self,
        id: &str,
        action: &str,
        value: Option<&str>,
        _expected_state_id: Option<&str>,
    ) -> Result<AxActOutcome> {
        self.act_element(id, action, value)
            .map(|()| AxActOutcome::default())
    }
}

pub trait KeepAwakeGuard: Send {}

pub trait KeepAwakeProvider: Send + Sync {
    fn acquire(&self) -> Box<dyn KeepAwakeGuard>;
}

pub trait CredentialStore: Send + Sync {
    fn read_secret(&self, key: &str) -> Result<Option<String>>;
    fn write_secret(&self, key: &str, value: &str) -> Result<()>;
    fn delete_secret(&self, key: &str) -> Result<()>;
}

pub trait WindowFinder: Send + Sync {
    fn list_windows(&self) -> Result<Vec<WindowSummary>>;
}

pub struct NoopKeepAwakeGuard;
impl KeepAwakeGuard for NoopKeepAwakeGuard {}

#[derive(Debug, Default, Clone)]
pub struct MemoryCredentialStore {
    values: Arc<Mutex<HashMap<String, String>>>,
}

impl CredentialStore for MemoryCredentialStore {
    fn read_secret(&self, key: &str) -> Result<Option<String>> {
        Ok(self.values.lock().unwrap().get(key).cloned())
    }

    fn write_secret(&self, key: &str, value: &str) -> Result<()> {
        self.values.lock().unwrap().insert(key.to_string(), value.to_string());
        Ok(())
    }

    fn delete_secret(&self, key: &str) -> Result<()> {
        self.values.lock().unwrap().remove(key);
        Ok(())
    }
}

#[derive(Debug, Default, Clone)]
pub struct MockActuator {
    pub executed: Arc<Mutex<Vec<String>>>,
}

impl InputActuator for MockActuator {
    fn execute_drive(&mut self, cmd: &ParsedCommand, _mapping: &DisplayMapping, _desktop: VirtualDesktopBounds) -> Result<()> {
        self.executed.lock().unwrap().push(format!("drive:{cmd:?}"));
        Ok(())
    }

    fn release_all(&mut self, _keys: &[String], _buttons: &[crate::commands::MouseButton]) -> Result<()> {
        Ok(())
    }
}

impl BackgroundActuator for MockActuator {
    fn execute_background(&mut self, cmd: &ParsedCommand, target_app: &str, _mapping: &DisplayMapping) -> Result<()> {
        self.executed.lock().unwrap().push(format!("bg:{target_app}:{cmd:?}"));
        Ok(())
    }
}
