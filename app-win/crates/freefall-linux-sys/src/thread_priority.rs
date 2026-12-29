#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealtimeClass {
    Capture,
    Input,
}

#[derive(Debug, Default)]
pub struct RealtimeBoost {
    pub active: bool,
    pub class: Option<RealtimeClass>,
}

pub fn boost_capture_thread() -> RealtimeBoost {
    RealtimeBoost {
        active: false,
        class: Some(RealtimeClass::Capture),
    }
}

pub fn boost_input_thread() -> RealtimeBoost {
    RealtimeBoost {
        active: false,
        class: Some(RealtimeClass::Input),
    }
}

pub fn set_background_priority() -> bool {
    false
}
