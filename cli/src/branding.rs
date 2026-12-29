// Single branding anchor so renaming the project later is a 2-file edit.
macro_rules! binary_name {
    () => {
        "kairos"
    };
}
pub const APP_NAME: &str = binary_name!();
pub const APP_TAGLINE: &str = "Hexagonal voice turn-taking & semantic endpointing lab";
pub const CONFIG_DIR_NAME: &str = APP_NAME;
pub const ENV_PREFIX: &str = "KAIROS";
pub fn key(name: &str) -> String {
    format!("{ENV_PREFIX}_{name}")
}
#[allow(dead_code)]
pub fn bundle_dir(suffix: &str) -> String {
    format!("{APP_NAME}-{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_dir_uses_app_name_prefix() {
        assert_eq!(APP_NAME, "kairos");
        assert_eq!(
            bundle_dir("eot-qwen25-0.5b-v4"),
            "kairos-eot-qwen25-0.5b-v4"
        );
        assert_eq!(bundle_dir("audio-tiny-v2"), "kairos-audio-tiny-v2");
    }
}
