use std::path::{Path, PathBuf};

const TRANSCRIBE_DLL_ENV: &str = "FREEFALL_TRANSCRIBE_DLL";
const TRANSCRIBE_DLL_FILE: &str = "transcribe.dll";

/// Standard managed and app-local locations for the local STT runtime.
const MANAGED_TRANSCRIBE_DLL_PATHS: &[&str] = &[
    r"C:\IFI_SourceCode\Utils\transcribe-cpp-vulkan\transcribe-native-windows-x86_64-cpu-vulkan\transcribe.dll",
    r"C:\IFI_SourceCode\Utils\transcribe-cpp-cuda\transcribe-native-windows-x86_64-cuda\transcribe.dll",
];

fn transcribe_dll_candidates(env_value: Option<&str>, exe_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(raw) = env_value.map(str::trim).filter(|value| !value.is_empty()) {
        candidates.push(PathBuf::from(raw));
    }
    if let Some(dir) = exe_dir {
        candidates.push(dir.join(TRANSCRIBE_DLL_FILE));
        candidates.push(dir.join("resources").join(TRANSCRIBE_DLL_FILE));
    }
    candidates.extend(
        MANAGED_TRANSCRIBE_DLL_PATHS
            .iter()
            .map(PathBuf::from),
    );
    candidates
}

fn first_existing_dll(candidates: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    candidates.into_iter().find(|path| path.is_file())
}

/// Read-only readiness probe for the local `transcribe.dll` runtime.
///
/// Checks `FREEFALL_TRANSCRIBE_DLL`, app-local locations next to the current
/// executable, and the standard managed runtime paths. Returns only a bool;
/// no path or secret value is returned or logged.
pub fn is_local_stt_available() -> bool {
    let env_value = std::env::var(TRANSCRIBE_DLL_ENV).ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    first_existing_dll(transcribe_dll_candidates(
        env_value.as_deref(),
        exe_dir.as_deref(),
    ))
    .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_include_env_app_and_managed_locations() {
        let env = r"D:\custom\transcribe.dll";
        let exe_dir = Path::new(r"C:\Freefall");
        let candidates = transcribe_dll_candidates(Some(env), Some(exe_dir));

        assert_eq!(candidates[0], PathBuf::from(env));
        assert!(candidates.contains(&exe_dir.join("transcribe.dll")));
        assert!(candidates.contains(&exe_dir.join("resources").join("transcribe.dll")));
        for managed in MANAGED_TRANSCRIBE_DLL_PATHS {
            assert!(candidates.contains(&PathBuf::from(managed)));
        }

        let blank_env = transcribe_dll_candidates(Some("   "), None);
        assert_eq!(blank_env.len(), MANAGED_TRANSCRIBE_DLL_PATHS.len());
    }

    #[test]
    fn first_existing_dll_detects_a_temp_file() {
        let dir = std::env::temp_dir().join(format!(
            "freefall-voice-stt-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let dll = dir.join("transcribe.dll");
        std::fs::write(&dll, b"").unwrap();

        assert_eq!(first_existing_dll(vec![dll.clone()]), Some(dll));
        assert!(first_existing_dll(vec![dir.join("missing.dll")]).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
