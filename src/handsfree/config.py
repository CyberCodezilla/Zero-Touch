"""YAML configuration and profile management for Hands-Free Desktop Control."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading
from typing import Any

import yaml

from handsfree.paths import get_app_root, resolve_app_path


ROOT_PHASE1_CONFIG_PATH = Path("config.yaml")
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
PROFILES_DIR = Path("profiles")
USER_CALIBRATION_PATH = Path("configs/calibration.yaml")


class ConfigError(ValueError):
    """Raised when required YAML config keys are missing or out of valid bounds."""


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into base without mutating inputs."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


@dataclass(slots=True)
class CameraConfig:
    device_index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 30
    idle_fps: int = 10
    paused_fps: int = 6
    idle_timeout_sec: float = 3.0
    idle_motion_threshold_px: float = 2.0
    adaptive_fps_enabled: bool = True
    mirror_horizontal: bool = True
    auto_clahe_enabled: bool = True
    luminance_check_interval_frames: int = 15
    dim_luma_threshold: float = 65.0
    critical_dark_threshold: float = 35.0
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    face_loss_pause_sec: float = 0.5


@dataclass(slots=True)
class MediaPipeConfig:
    model_path: str = "models/face_landmarker.task"
    num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    face_loss_timeout_sec: float = 0.5


@dataclass(slots=True)
class OneEuroFilterConfig:
    min_cutoff: float = 1.0
    beta: float = 0.05
    d_cutoff: float = 1.0


@dataclass(slots=True)
class CursorLatchConfig:
    enabled: bool = True
    buffer_duration_ms: int = 300
    rewind_ms: int = 150


@dataclass(slots=True)
class CalibrationConfig:
    neutral_duration_sec: float = 3.0
    gesture_duration_sec: float = 2.0
    alpha_on: float = 0.65
    alpha_off: float = 0.35
    min_dynamic_range: float = 0.15


@dataclass(slots=True)
class PointerConfig:
    mode: str = "offset"  # "offset", "relative", or "absolute"
    tracking_mode: str = "landmark"  # "landmark", "pose_matrix", or "hybrid"
    anchor_landmark_id: int = 168
    min_cutoff: float = 1.0
    beta: float = 0.05
    d_cutoff: float = 1.0
    sensitivity_x: float = 2.2
    sensitivity_y: float = 2.2
    dead_zone_px: float = 3.0
    acceleration_power: float = 1.15
    acceleration_scale: float = 14.0
    deadzone: float = 0.0018
    scroll_sensitivity: float = 32.0
    scroll_deadzone: float = 0.004
    latch_buffer_ms: int = 300
    rewind_ms: float = 150.0
    anchor_source: str = "hybrid"
    virtual_screen: bool = False
    adaptive_pump: bool = True
    pump_hz_cap: int = 144


@dataclass(slots=True)
class GestureItemConfig:
    enabled: bool = True
    action: str = "left_click"
    on_threshold: float = 0.45
    off_threshold: float = 0.25
    hold_ms: int = 120
    cooldown_ms: int = 350
    trigger_mode: str = "click"
    vad_gated: bool = False
    baseline: float = 0.05
    peak: float = 0.85
    blendshapes: list[str] = field(default_factory=list)
    combine: str = "mean"  # "mean", "min", "max"
    opposing_blendshape: str | None = None
    asymmetry_margin: float = 0.25


@dataclass(slots=True)
class GesturesConfig:
    wink_asymmetry_min: float = 0.25
    wink_opposing_max: float = 0.35
    items: dict[str, GestureItemConfig] = field(default_factory=dict)


@dataclass(slots=True)
class HandConfig:
    width: int = 320
    height: int = 240
    wide_capture_width: int = 1280
    wide_capture_height: int = 720
    wide_capture_fps: int = 30
    mapping_mode: str = "direct"  # "direct" (ergonomic 1:1 with hand) | "calibrated_reach" | "relative"
    feel_preset: str = "balanced"  # "steadier" | "balanced" | "faster"
    monitor_id: str | None = None
    mirror_horizontal: bool = True
    probe_allow_low_zoom: bool = False
    reach_left: float | None = None
    reach_center_x: float | None = None
    reach_right: float | None = None
    reach_up: float | None = None
    reach_center_y: float | None = None
    reach_down: float | None = None
    reach_noise_x: float = 0.0
    reach_noise_y: float = 0.0
    reach_palm_width_px: float | None = None
    reach_frame_width: int = 0
    reach_frame_height: int = 0
    reach_aspect_ratio: float | None = None
    reach_mirrored: bool | None = None
    active_margin_x: float = 0.16
    active_margin_y: float = 0.16
    dead_zone_px: float = 1.5
    gesture_scheme: str = "pinch_click"  # "pinch_click" (Thumb+Index=Click, Thumb+Middle=Drag, Thumb+Ring=Right) | "curl_tap"
    double_tap_mode: str = "immediate_second_click"  # "immediate_second_click" | "synthetic_double"
    rewind_ms: float = 100.0
    click_hold_ms: int = 55
    pinch_on_threshold: float = 0.048
    pinch_off_threshold: float = 0.075
    drag_pinch_on_threshold: float = 0.048
    drag_pinch_off_threshold: float = 0.075
    tap_on_threshold: float = 0.42
    tap_off_threshold: float = 0.24
    double_tap_window_ms: int = 320
    hold_ms: int = 100
    cooldown_ms: int = 300
    sensitivity_x: float = 1900.0
    sensitivity_y: float = 1500.0


@dataclass(slots=True)
class AudioConfig:
    enabled: bool = True
    sample_rate: int = 16000
    chunk_samples: int = 512
    pre_roll_ms: int = 200
    vad_threshold: float = 0.50
    vad_tail_ms: int = 300
    command_silence_ms: int = 400
    dictation_silence_ms: int = 800
    asr_backend: str = "vosk"
    asr_language: str = "en-us"
    command_model_path: str | None = None
    command_confidence_min: float = 0.75
    dictation_enabled: bool = True
    dictation_backend: str = "faster_whisper_int8"
    dictation_model: str = "tiny.en"
    dictation_compute_type: str = "int8"
    dictation_cpu_threads: int = 1
    dictation_idle_unload_sec: float = 60.0
    confirmation_timeout_sec: float = 4.0
    wake_phrase: str = "wake"
    sleep_phrase: str = "sleep"
    exit_dictation_phrase: str = "stop dictation"
    confirm_phrase: str = "confirm"
    cancel_phrase: str = "cancel"
    destructive_commands: list[str] = field(default_factory=lambda: ["close window", "delete"])
    commands: dict[str, dict[str, Any]] = field(default_factory=dict)
    app_shortcuts: dict[str, list[str]] = field(default_factory=dict)


@dataclass(slots=True)
class HotkeysConfig:
    kill_switch: str = "<ctrl>+<shift>+q"
    pause_toggle: str = "<ctrl>+<shift>+p"
    recenter: str = "<ctrl>+<shift>+r"
    emergency_stop: str = "<ctrl>+<alt>+<esc>"
    toggle_pause: str = "<ctrl>+<alt>+p"


@dataclass(slots=True)
class ArbiterConfig:
    vad_mouth_suppression_enabled: bool = True
    cross_modality_click_lock_ms: int = 200
    scroll_sensitivity: float = 1.5
    scroll_dead_zone_px: float = 8.0


@dataclass(slots=True)
class ProfilesConfig:
    directory: str = "profiles"
    active_profile: str = "default"


@dataclass(slots=True)
class PerformanceConfig:
    adaptive_fps_enabled: bool = True
    active_fps_cap: int = 30
    idle_fps: int = 10
    paused_fps: int = 6
    idle_timeout_sec: float = 3.0
    idle_motion_threshold_px: float = 2.0


@dataclass(slots=True)
class LightingConfig:
    auto_clahe_enabled: bool = True
    check_interval_frames: int = 15
    dark_threshold: float = 65.0
    critical_dark_threshold: float = 35.0
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8


@dataclass(slots=True)
class HandProfileConfig:
    enabled: bool = False
    model_path: str = "models/hand_landmarker.task"
    capture_width: int = 320
    capture_height: int = 240
    pinch_threshold: float = 0.05


@dataclass(slots=True)
class UIConfig:
    show_hud: bool = True
    hud_opacity: float = 0.85
    hud_position: str = "top_right"
    click_through: bool = True
    audio_cues_enabled: bool = False
    show_preview: bool = False
    show_tutorial_on_startup: bool = True
    cursor_halo_enabled: bool = True
    halo_mode: str = "full"  # "full" | "click_only" | "off"


@dataclass(slots=True)
class ModelsConfig:
    dir: str = "models"
    face_landmarker: str = "models/face_landmarker.task"
    hand_landmarker: str = "models/hand_landmarker.task"
    silero_vad: str = "models/silero_vad.onnx"
    vosk_en_us: str = "models/vosk-model-small-en-us-0.15"
    vosk_en_in: str = "models/vosk-model-small-en-in-0.4"


@dataclass(slots=True)
class TelemetryConfig:
    enabled: bool = True
    log_file: str = "logs/phase1_metrics.csv"
    log_interval_sec: float = 1.0
    log_dir: str = "logs"


@dataclass(slots=True)
class VoiceOSConfig:
    enabled: bool = True
    open_vocabulary_enabled: bool = True
    keep_whisper_hot_in_voice_mode: bool = True
    ui_automation_max_elements: int = 250
    ui_automation_max_depth: int = 12
    ui_automation_cache_ttl_ms: float = 350.0
    grounding_reject_threshold: float = 0.58
    grounding_accept_threshold: float = 0.68
    grounding_ambiguity_margin: float = 0.08
    number_pick_timeout_sec: float = 6.0
    whisper_min_avg_logprob: float = -1.15
    whisper_max_no_speech_prob: float = 0.65
    max_prompt_labels: int = 40
    require_wake_in_noise: bool = False
    tts_enabled: bool = True
    captions_only: bool = False
    tts_echo_tail_ms: float = 350.0
    clarification_timeout_sec: float = 8.0
    clarification_max_retries: int = 2
    uncalibrated_confidence_gate: bool = True
    calibrated_threshold_fast: float = 0.72
    calibrated_margin_min: float = 0.12
    whisper_retry_max_attempts: int = 1
    engine_version: str = "v2"  # "v2" (brokered v2 pipeline) | "legacy" (rollback toggle, broker still enforced)
    require_trusted_ui_for_external_send: bool = False


@dataclass(slots=True)
class AppConfig:
    profile_name: str = "default"
    tracking_mode: str = "face"
    camera: CameraConfig = field(default_factory=CameraConfig)
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    one_euro_filter: OneEuroFilterConfig = field(default_factory=OneEuroFilterConfig)
    cursor_latch: CursorLatchConfig = field(default_factory=CursorLatchConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    pointer: PointerConfig = field(default_factory=PointerConfig)
    gestures: GesturesConfig = field(default_factory=GesturesConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    arbiter: ArbiterConfig = field(default_factory=ArbiterConfig)
    profiles: ProfilesConfig = field(default_factory=ProfilesConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    lighting: LightingConfig = field(default_factory=LightingConfig)
    hand_profile: HandProfileConfig = field(default_factory=HandProfileConfig)
    hotkeys: HotkeysConfig = field(default_factory=HotkeysConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    voice_os: VoiceOSConfig = field(default_factory=VoiceOSConfig)


def _read_yaml(path: Path, required: bool = False) -> dict[str, Any]:
    if not path.exists():
        if required:
            raise ConfigError(f"Required configuration file not found: {path}")
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        if required:
            raise ConfigError(f"Configuration file {path} is empty.")
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def _validate_strict_phase1_keys(raw: dict[str, Any], source: Path) -> None:
    required_sections = {
        "camera": ("device_index", "width", "height", "target_fps", "mirror_horizontal"),
        "mediapipe": ("model_path", "face_loss_timeout_sec"),
        "pointer": ("tracking_mode", "sensitivity_x", "sensitivity_y", "dead_zone_px"),
        "one_euro_filter": ("min_cutoff", "beta", "d_cutoff"),
        "hotkeys": ("kill_switch", "pause_toggle", "recenter"),
        "telemetry": ("enabled", "log_file", "log_interval_sec"),
    }
    for section, keys in required_sections.items():
        sec_val = raw.get(section)
        if not isinstance(sec_val, dict):
            raise ConfigError(f"Missing required config section '{section}' in {source}")
        for k in keys:
            if k not in sec_val:
                raise ConfigError(f"Missing required config key '{section}.{k}' in {source}")


def _parse_gesture_item(raw_item: dict[str, Any]) -> GestureItemConfig:
    """Normalize both Phase 2 schema aliases (t_on/t_off/min_hold_ms) and full schema."""
    item = dict(raw_item)
    if "t_on" in item:
        item.setdefault("on_threshold", item.pop("t_on"))
    else:
        item.pop("t_on", None)
    if "t_off" in item:
        item.setdefault("off_threshold", item.pop("t_off"))
    else:
        item.pop("t_off", None)
    if "min_hold_ms" in item:
        item.setdefault("hold_ms", item.pop("min_hold_ms"))
    else:
        item.pop("min_hold_ms", None)
    return GestureItemConfig(**item)


def _build_app_config(raw: dict[str, Any]) -> AppConfig:
    cam_raw = dict(raw.get("camera", {}))
    mp_raw = dict(raw.get("mediapipe", {}))
    oef_raw = dict(raw.get("one_euro_filter", {}))
    latch_raw = dict(raw.get("cursor_latch", {}))
    cal_raw = dict(raw.get("calibration", {}))
    ptr_raw = dict(raw.get("pointer", {}))
    gest_raw = dict(raw.get("gestures", {}))
    hand_raw = raw.get("hand", {})
    aud_raw = dict(raw.get("audio", {}))
    voice_raw = raw.get("voice")
    cmd_asr_raw = raw.get("command_asr")
    dict_asr_raw = raw.get("dictation_asr")
    voice_cmds_raw = raw.get("voice_commands")

    if isinstance(voice_raw, dict):
        for k_src, k_dst in (
            ("enabled", "enabled"),
            ("sample_rate", "sample_rate"),
            ("chunk_samples", "chunk_samples"),
            ("pre_roll_ms", "pre_roll_ms"),
            ("vad_threshold", "vad_threshold"),
            ("vad_tail_ms", "vad_tail_ms"),
            ("command_silence_ms", "command_silence_ms"),
            ("dictation_silence_ms", "dictation_silence_ms"),
        ):
            if k_src in voice_raw:
                aud_raw[k_dst] = voice_raw[k_src]

    if isinstance(cmd_asr_raw, dict):
        if "engine" in cmd_asr_raw:
            aud_raw["asr_backend"] = cmd_asr_raw["engine"]
        if "model_path" in cmd_asr_raw:
            aud_raw["command_model_path"] = cmd_asr_raw["model_path"]
        if "min_confidence" in cmd_asr_raw:
            aud_raw["command_confidence_min"] = cmd_asr_raw["min_confidence"]
        if "confirm_timeout_sec" in cmd_asr_raw:
            aud_raw["confirmation_timeout_sec"] = cmd_asr_raw["confirm_timeout_sec"]

    if isinstance(dict_asr_raw, dict):
        if "enabled" in dict_asr_raw:
            aud_raw["dictation_enabled"] = dict_asr_raw["enabled"]
        if "engine" in dict_asr_raw:
            aud_raw["dictation_backend"] = dict_asr_raw["engine"]
        if "model_path" in dict_asr_raw:
            aud_raw["dictation_model"] = dict_asr_raw["model_path"]
        if "exit_phrase" in dict_asr_raw:
            aud_raw["exit_dictation_phrase"] = dict_asr_raw["exit_phrase"]
        if "unload_after_idle_sec" in dict_asr_raw:
            aud_raw["dictation_idle_unload_sec"] = dict_asr_raw["unload_after_idle_sec"]

    if isinstance(voice_cmds_raw, dict):
        aud_raw["commands"] = _deep_merge(aud_raw.get("commands", {}), voice_cmds_raw)

    hk_raw = dict(raw.get("hotkeys", {}))
    arb_raw = dict(raw.get("arbiter", {}))
    prof_raw = dict(raw.get("profiles", {}))
    perf_raw = dict(raw.get("performance", {}))
    light_raw = dict(raw.get("lighting", {}))
    hand_prof_raw = dict(raw.get("hand_profile", {}))
    ui_raw = dict(raw.get("ui", {}))
    mod_raw = dict(raw.get("models", {}))

    if perf_raw:
        cam_raw.setdefault("adaptive_fps_enabled", perf_raw.get("adaptive_fps_enabled", True))
        if "active_fps_cap" in perf_raw:
            cam_raw["target_fps"] = perf_raw["active_fps_cap"]
        if "idle_fps" in perf_raw:
            cam_raw["idle_fps"] = perf_raw["idle_fps"]
        if "paused_fps" in perf_raw:
            cam_raw["paused_fps"] = perf_raw["paused_fps"]
        if "idle_timeout_sec" in perf_raw:
            cam_raw["idle_timeout_sec"] = perf_raw["idle_timeout_sec"]
        if "idle_motion_threshold_px" in perf_raw:
            cam_raw["idle_motion_threshold_px"] = perf_raw["idle_motion_threshold_px"]

    if light_raw:
        if "auto_clahe_enabled" in light_raw:
            cam_raw["auto_clahe_enabled"] = light_raw["auto_clahe_enabled"]
        if "check_interval_frames" in light_raw:
            cam_raw["luminance_check_interval_frames"] = light_raw["check_interval_frames"]
        if "dark_threshold" in light_raw:
            cam_raw["dim_luma_threshold"] = light_raw["dark_threshold"]
        if "critical_dark_threshold" in light_raw:
            cam_raw["critical_dark_threshold"] = light_raw["critical_dark_threshold"]
        if "clahe_clip_limit" in light_raw:
            cam_raw["clahe_clip_limit"] = light_raw["clahe_clip_limit"]
        if "clahe_grid_size" in light_raw:
            cam_raw["clahe_grid_size"] = light_raw["clahe_grid_size"]

    if hand_prof_raw:
        if hand_prof_raw.get("enabled") is True:
            raw = dict(raw)
            raw["tracking_mode"] = "hand"
        if "model_path" in hand_prof_raw:
            mod_raw["hand_landmarker"] = hand_prof_raw["model_path"]
        hand_raw = dict(hand_raw)
        if "capture_width" in hand_prof_raw:
            hand_raw.setdefault("width", hand_prof_raw["capture_width"])
        if "capture_height" in hand_prof_raw:
            hand_raw.setdefault("height", hand_prof_raw["capture_height"])
        if "pinch_threshold" in hand_prof_raw:
            hand_raw.setdefault("pinch_on_threshold", hand_prof_raw["pinch_threshold"])

    hud_raw = raw.get("hud")
    if isinstance(hud_raw, dict):
        if "enabled" in hud_raw:
            ui_raw["show_hud"] = hud_raw["enabled"]
        if "position" in hud_raw:
            ui_raw["hud_position"] = hud_raw["position"]
        if "opacity" in hud_raw:
            ui_raw["hud_opacity"] = hud_raw["opacity"]
        if "click_through" in hud_raw:
            ui_raw["click_through"] = hud_raw["click_through"]
        if "audio_cues_enabled" in hud_raw:
            ui_raw["audio_cues_enabled"] = hud_raw["audio_cues_enabled"]
        if "show_tutorial_on_startup" in hud_raw:
            ui_raw["show_tutorial_on_startup"] = hud_raw["show_tutorial_on_startup"]
        if "cursor_halo_enabled" in hud_raw:
            ui_raw["cursor_halo_enabled"] = hud_raw["cursor_halo_enabled"]
        if "halo_mode" in hud_raw:
            ui_raw["halo_mode"] = hud_raw["halo_mode"]
    tel_raw = dict(raw.get("telemetry", {}))
    vos_raw = dict(raw.get("voice_os", {}))

    if oef_raw:
        ptr_raw.setdefault("min_cutoff", oef_raw.get("min_cutoff", 1.0))
        ptr_raw.setdefault("beta", oef_raw.get("beta", 0.05))
        ptr_raw.setdefault("d_cutoff", oef_raw.get("d_cutoff", 1.0))
    else:
        oef_raw = {
            "min_cutoff": ptr_raw.get("min_cutoff", 1.0),
            "beta": ptr_raw.get("beta", 0.05),
            "d_cutoff": ptr_raw.get("d_cutoff", 1.0),
        }

    if latch_raw:
        ptr_raw.setdefault("latch_buffer_ms", latch_raw.get("buffer_duration_ms", 300))
        ptr_raw.setdefault("rewind_ms", latch_raw.get("rewind_ms", 150))
    else:
        latch_raw = {
            "enabled": True,
            "buffer_duration_ms": ptr_raw.get("latch_buffer_ms", 300),
            "rewind_ms": ptr_raw.get("rewind_ms", 150),
        }

    if "model_path" in mp_raw:
        mod_raw.setdefault("face_landmarker", mp_raw["model_path"])
    elif "face_landmarker" in mod_raw:
        mp_raw.setdefault("model_path", mod_raw["face_landmarker"])

    if "face_loss_timeout_sec" in mp_raw:
        cam_raw.setdefault("face_loss_pause_sec", mp_raw["face_loss_timeout_sec"])
    elif "face_loss_pause_sec" in cam_raw:
        mp_raw.setdefault("face_loss_timeout_sec", cam_raw["face_loss_pause_sec"])

    # Support either gestures.items.<name> or flat Phase 2 gestures.<name> overrides
    nested_items = gest_raw.get("items") if isinstance(gest_raw.get("items"), dict) else {}
    flat_items = {
        k: v
        for k, v in gest_raw.items()
        if k not in {"wink_asymmetry_min", "wink_opposing_max", "items"} and isinstance(v, dict)
    }
    raw_items = _deep_merge(nested_items, flat_items)
    if "eyebrow_raise" in raw_items and "brow_raise" in raw_items and "brow_raise" not in flat_items:
        raw_items.pop("brow_raise", None)
    if "eyes_closed_long" in raw_items and "both_eyes_closed" in raw_items and "both_eyes_closed" not in flat_items:
        raw_items.pop("both_eyes_closed", None)

    gesture_items: dict[str, GestureItemConfig] = {}
    for name, item in raw_items.items():
        gesture_items[name] = _parse_gesture_item(item)

    cfg = AppConfig(
        profile_name=raw.get("profile_name", "default"),
        tracking_mode=raw.get("tracking_mode", "face"),
        camera=CameraConfig(**cam_raw),
        mediapipe=MediaPipeConfig(**mp_raw),
        one_euro_filter=OneEuroFilterConfig(**oef_raw),
        cursor_latch=CursorLatchConfig(**latch_raw),
        calibration=CalibrationConfig(**cal_raw),
        pointer=PointerConfig(**ptr_raw),
        gestures=GesturesConfig(
            wink_asymmetry_min=float(gest_raw.get("wink_asymmetry_min", 0.25)),
            wink_opposing_max=float(gest_raw.get("wink_opposing_max", 0.35)),
            items=gesture_items,
        ),
        hand=HandConfig(**hand_raw),
        audio=AudioConfig(**aud_raw),
        arbiter=ArbiterConfig(**arb_raw),
        profiles=ProfilesConfig(**prof_raw),
        performance=PerformanceConfig(**perf_raw),
        lighting=LightingConfig(**light_raw),
        hand_profile=HandProfileConfig(**hand_prof_raw),
        hotkeys=HotkeysConfig(**hk_raw),
        ui=UIConfig(**ui_raw),
        models=ModelsConfig(**mod_raw),
        telemetry=TelemetryConfig(**tel_raw),
        voice_os=VoiceOSConfig(**vos_raw),
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: AppConfig) -> None:
    """Validate critical invariants to fail fast on missing or out-of-bounds YAML settings."""
    if cfg.tracking_mode not in {"face", "hand", "voice"}:
        raise ConfigError(
            f"tracking_mode must be 'face', 'hand', or 'voice' (mutually exclusive), got {cfg.tracking_mode!r}"
        )
    if cfg.camera.device_index < 0:
        raise ConfigError(f"camera.device_index must be >= 0, got {cfg.camera.device_index}")
    if cfg.camera.width <= 0 or cfg.camera.height <= 0:
        raise ConfigError(f"camera resolution must be positive, got {cfg.camera.width}x{cfg.camera.height}")
    if cfg.camera.target_fps <= 0 or cfg.camera.idle_fps <= 0:
        raise ConfigError("camera FPS targets must be positive")
    for conf_name, val in (
        ("min_face_detection_confidence", cfg.mediapipe.min_face_detection_confidence),
        ("min_face_presence_confidence", cfg.mediapipe.min_face_presence_confidence),
        ("min_tracking_confidence", cfg.mediapipe.min_tracking_confidence),
    ):
        if not (0.0 <= val <= 1.0):
            raise ConfigError(f"mediapipe.{conf_name} must be in [0.0, 1.0], got {val}")
    if cfg.mediapipe.face_loss_timeout_sec <= 0.0:
        raise ConfigError("mediapipe.face_loss_timeout_sec must be > 0")
    if cfg.pointer.mode not in {"offset", "relative", "absolute"}:
        raise ConfigError(f"pointer.mode must be 'offset', 'relative', or 'absolute', got {cfg.pointer.mode!r}")
    if cfg.pointer.tracking_mode not in {"landmark", "pose_matrix", "hybrid"}:
        raise ConfigError(
            f"pointer.tracking_mode must be 'landmark', 'pose_matrix', or 'hybrid', got {cfg.pointer.tracking_mode!r}"
        )
    if not (0 <= cfg.pointer.anchor_landmark_id < 478):
        raise ConfigError(f"pointer.anchor_landmark_id out of range [0, 477]: {cfg.pointer.anchor_landmark_id}")
    if cfg.pointer.sensitivity_x <= 0 or cfg.pointer.sensitivity_y <= 0:
        raise ConfigError("pointer sensitivity_x and sensitivity_y must be > 0")
    if cfg.pointer.dead_zone_px < 0.0:
        raise ConfigError("pointer.dead_zone_px must be >= 0")
    if cfg.one_euro_filter.min_cutoff <= 0 or cfg.one_euro_filter.d_cutoff <= 0 or cfg.one_euro_filter.beta < 0:
        raise ConfigError("one_euro_filter parameters invalid: min_cutoff > 0, d_cutoff > 0, beta >= 0 required")
    if cfg.cursor_latch.rewind_ms > cfg.cursor_latch.buffer_duration_ms:
        raise ConfigError("cursor_latch.rewind_ms cannot exceed cursor_latch.buffer_duration_ms")
    if cfg.pointer.rewind_ms > cfg.pointer.latch_buffer_ms:
        raise ConfigError("pointer.rewind_ms cannot exceed pointer.latch_buffer_ms")
    if not (0.0 < cfg.calibration.alpha_off < cfg.calibration.alpha_on <= 1.0):
        raise ConfigError("calibration requires 0 < alpha_off < alpha_on <= 1.0")
    if cfg.telemetry.log_interval_sec <= 0:
        raise ConfigError("telemetry.log_interval_sec must be > 0")
    for name, item in cfg.gestures.items.items():
        if item.off_threshold >= item.on_threshold:
            raise ConfigError(
                f"Gesture '{name}' hysteresis invalid: off_threshold ({item.off_threshold}) "
                f"must be < on_threshold ({item.on_threshold})"
            )
        if item.hold_ms < 0 or item.cooldown_ms < 0:
            raise ConfigError(f"Gesture '{name}' durations must be non-negative")
    if cfg.hand.gesture_scheme not in {"pinch_click", "curl_tap"}:
        raise ConfigError(
            f"hand.gesture_scheme must be 'pinch_click' or 'curl_tap', got {cfg.hand.gesture_scheme!r}"
        )
    if cfg.hand.double_tap_mode not in {"immediate_second_click", "synthetic_double"}:
        raise ConfigError(
            "hand.double_tap_mode must be 'immediate_second_click' or 'synthetic_double', "
            f"got {cfg.hand.double_tap_mode!r}"
        )
    if cfg.hand.rewind_ms < 0.0 or cfg.hand.click_hold_ms < 0:
        raise ConfigError("hand.rewind_ms and hand.click_hold_ms must be non-negative")
    if not (0.0 < cfg.hand.pinch_on_threshold < cfg.hand.pinch_off_threshold):
        raise ConfigError("hand pinch hysteresis requires 0 < pinch_on_threshold < pinch_off_threshold")
    if not (0.0 < cfg.hand.drag_pinch_on_threshold < cfg.hand.drag_pinch_off_threshold):
        raise ConfigError(
            "hand drag_pinch hysteresis requires 0 < drag_pinch_on_threshold < drag_pinch_off_threshold"
        )
    if not (30 <= int(cfg.pointer.pump_hz_cap) <= 245):
        raise ConfigError(f"pointer.pump_hz_cap must be in [30, 245], got {cfg.pointer.pump_hz_cap}")
    if cfg.ui.halo_mode not in {"full", "click_only", "off"}:
        raise ConfigError(f"ui.halo_mode must be 'full', 'click_only', or 'off', got {cfg.ui.halo_mode!r}")
    if cfg.hand.mapping_mode not in {"direct", "relative", "calibrated_reach"}:
        raise ConfigError(
            f"hand.mapping_mode must be 'direct', 'relative', or 'calibrated_reach', got {cfg.hand.mapping_mode!r}"
        )
    if cfg.hand.feel_preset not in {"steadier", "balanced", "faster"}:
        raise ConfigError(
            f"hand.feel_preset must be 'steadier', 'balanced', or 'faster', got {cfg.hand.feel_preset!r}"
        )
    if (
        cfg.hand.reach_left is not None
        and cfg.hand.reach_center_x is not None
        and cfg.hand.reach_right is not None
    ):
        if not (0.0 <= cfg.hand.reach_left < cfg.hand.reach_center_x < cfg.hand.reach_right <= 1.0):
            raise ConfigError("hand reach X calibration requires 0 <= reach_left < reach_center_x < reach_right <= 1")
    if (
        cfg.hand.reach_up is not None
        and cfg.hand.reach_center_y is not None
        and cfg.hand.reach_down is not None
    ):
        if not (0.0 <= cfg.hand.reach_up < cfg.hand.reach_center_y < cfg.hand.reach_down <= 1.0):
            raise ConfigError("hand reach Y calibration requires 0 <= reach_up < reach_center_y < reach_down <= 1")
    if cfg.voice_os.clarification_max_retries < 1:
        raise ConfigError("voice_os.clarification_max_retries must be >= 1")
    if cfg.voice_os.clarification_timeout_sec <= 0.0:
        raise ConfigError("voice_os.clarification_timeout_sec must be > 0")
    if cfg.voice_os.tts_echo_tail_ms < 0.0:
        raise ConfigError("voice_os.tts_echo_tail_ms must be >= 0")


def resolve_profile_path(profile: str | Path, profiles_dir: Path = PROFILES_DIR) -> Path:
    """Resolve a profile name ('coding') or explicit path to a YAML file."""
    p = Path(profile)
    if p.is_absolute() or p.suffix in {".yaml", ".yml"} or p.exists():
        return resolve_app_path(p)
    return resolve_app_path(profiles_dir) / f"{profile}.yaml"


def list_profiles(profiles_dir: Path = PROFILES_DIR) -> list[str]:
    """List available profile names from the profiles directory."""
    resolved = resolve_app_path(profiles_dir)
    if not resolved.exists():
        return ["default"]
    names = sorted(p.stem for p in resolved.glob("*.yaml"))
    return names or ["default"]


_settings_lock = threading.RLock()


def _settings_path(name: str) -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "HandsFreeControl" / name


def _read_settings(path: Path) -> dict[str, Any]:
    for candidate in (path, path.with_suffix(path.suffix + ".bak")):
        if candidate.exists():
            try:
                values = _read_yaml(candidate, required=True)
                if values.get("schema_version", 1) == 1:
                    return values
            except (ConfigError, yaml.YAMLError, OSError, UnicodeError):
                continue
    return {}


def _replace_yaml(path: Path, values: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(values, fh, sort_keys=False)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _update_settings(path: Path, patch: dict[str, Any]) -> Path:
    with _settings_lock:
        existing = _read_settings(path)
        if existing:
            _replace_yaml(path.with_suffix(path.suffix + ".bak"), existing)
        _replace_yaml(path, _deep_merge(existing, dict(patch, schema_version=1)))
    return path


def load_config(
    profile: str | Path = "default",
    base_path: Path = DEFAULT_CONFIG_PATH,
    calibration_path: Path = USER_CALIBRATION_PATH,
    profiles_dir: Path = PROFILES_DIR,
    strict_config_path: Path | None = None,
) -> AppConfig:
    """Load configuration, optionally validating a standalone Phase 1 config.yaml file strictly."""
    app_root = get_app_root()
    resolved_base = resolve_app_path(base_path, app_root)
    resolved_cal = resolve_app_path(calibration_path, app_root)
    resolved_root_p1 = resolve_app_path(ROOT_PHASE1_CONFIG_PATH, app_root)

    calibration = _read_settings(resolved_cal)
    if calibration_path == USER_CALIBRATION_PATH:
        calibration = _deep_merge(calibration, _read_settings(_settings_path("calibration.yaml")))
    preferences = _read_settings(_settings_path("preferences.yaml"))

    if strict_config_path is not None:
        resolved_strict = resolve_app_path(strict_config_path, app_root)
        raw_strict = _read_yaml(resolved_strict, required=True)
        _validate_strict_phase1_keys(raw_strict, resolved_strict)
        merged = _deep_merge(_read_yaml(resolved_base), raw_strict)
        return _build_app_config(_deep_merge(_deep_merge(merged, calibration), preferences))

    merged = _read_yaml(resolved_base)
    if resolved_root_p1.exists() and profile == "default":
        phase1_raw = _read_yaml(resolved_root_p1)
        merged = _deep_merge(merged, phase1_raw)
    profile_path = resolve_profile_path(profile, profiles_dir=profiles_dir)
    if profile_path.exists():
        merged = _deep_merge(merged, _read_yaml(profile_path))
    return _build_app_config(_deep_merge(_deep_merge(merged, calibration), preferences))


def save_calibration_yaml(
    calibrated_gestures: dict[str, dict[str, float]],
    output_path: Path = USER_CALIBRATION_PATH,
) -> Path:
    """Persist per-user calibrated gesture thresholds to YAML."""
    path = _settings_path("calibration.yaml") if output_path == USER_CALIBRATION_PATH else resolve_app_path(output_path)
    return _update_settings(path, {"gestures": {"items": calibrated_gestures}})


def save_ui_preferences(
    show_tutorial_on_startup: bool | None = None,
    cursor_halo_enabled: bool | None = None,
    config_path: Path | None = None,
) -> Path:
    """Persist user UI preferences (e.g. skip startup tutorial) into root config.yaml."""
    resolved_out = _settings_path("preferences.yaml") if config_path is None else resolve_app_path(config_path)
    ui_patch: dict[str, Any] = {}
    hud_patch: dict[str, Any] = {}
    if show_tutorial_on_startup is not None:
        ui_patch["show_tutorial_on_startup"] = bool(show_tutorial_on_startup)
        hud_patch["show_tutorial_on_startup"] = bool(show_tutorial_on_startup)
    if cursor_halo_enabled is not None:
        ui_patch["cursor_halo_enabled"] = bool(cursor_halo_enabled)
        hud_patch["cursor_halo_enabled"] = bool(cursor_halo_enabled)
    patch: dict[str, Any] = {}
    if ui_patch:
        patch["ui"] = ui_patch
    if hud_patch:
        patch["hud"] = hud_patch
    return _update_settings(resolved_out, patch)


def save_hand_calibration(
    hand_patch: dict[str, Any],
    output_path: Path = USER_CALIBRATION_PATH,
) -> Path:
    """Persist per-user calibrated hand reach/threshold settings atomically."""
    path = _settings_path("calibration.yaml") if output_path == USER_CALIBRATION_PATH else resolve_app_path(output_path)
    return _update_settings(path, {"hand": dict(hand_patch)})


def save_preferences_patch(
    patch: dict[str, Any],
    config_path: Path | None = None,
) -> Path:
    """Persist user preference overrides atomically into preferences.yaml."""
    resolved_out = _settings_path("preferences.yaml") if config_path is None else resolve_app_path(config_path)
    return _update_settings(resolved_out, dict(patch))


def load_camera_mode_cache(cache_path: Path | None = None) -> dict[str, Any]:
    """Load cached camera setup probe modes keyed by device and capture mode."""
    resolved = _settings_path("camera_modes.yaml") if cache_path is None else resolve_app_path(cache_path)
    return _read_settings(resolved)


def save_camera_mode_cache(
    key: str,
    entry: dict[str, Any],
    cache_path: Path | None = None,
) -> Path:
    """Persist a validated camera mode probe result atomically by key."""
    resolved = _settings_path("camera_modes.yaml") if cache_path is None else resolve_app_path(cache_path)
    return _update_settings(resolved, {"modes": {str(key): dict(entry)}})
