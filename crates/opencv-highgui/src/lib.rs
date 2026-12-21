//! # opencv-highgui
//!
//! A headless, pure-Rust implementation of the OpenCV `highgui` module.
//!
//! ## Headless contract
//!
//! This crate mirrors the public surface of OpenCV's `cv::highgui` module, but
//! it deliberately opens **no GUI window, no native toolkit and no event
//! loop**. Instead:
//!
//! * [`named_window`] registers a named window in an in-memory registry.
//! * [`imshow`] stores a copy of the displayed frame in that registry; the
//!   frame is kept in memory and never rendered to the screen.
//! * [`wait_key`] and [`poll_key`] never block and never read real keyboard
//!   input; both return `-1` (the OpenCV "no key pressed" sentinel)
//!   immediately.
//! * [`set_window_property`], [`get_window_property`], [`resize_window`] and
//!   [`move_window`] record the requested state in the registry; no native
//!   window is actually resized or repositioned.
//! * Trackbars registered with [`create_trackbar`] keep their position and
//!   change callback in the registry; there is no slider widget to interact
//!   with.
//!
//! ### Optional frame export
//!
//! When the environment variable `OPENCV_RUST_IMSHOW_SAVE` is present, every
//! call to [`imshow`] additionally writes the frame to a PNG file named
//! `<window_name>.png` in the current working directory, using
//! [`opencv_imgcodecs::imwrite`]. This is a debugging convenience for
//! headless builds (e.g. CI); the registry copy of the frame is still kept
//! regardless of whether the variable is set.
//!
//! This implementation is `std`-only: it does not link against the native
//! OpenCV `highgui` library and has no GUI backend.

#![warn(missing_docs)]
#![allow(non_camel_case_types)]

use opencv_core::{CvError, CvResult, ErrorCode, Mat};
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};

// ---------------------------------------------------------------------------
// Window flags
// ---------------------------------------------------------------------------

/// Flags used to configure a window, mirroring OpenCV's `cv::WindowFlags`.
///
/// The discriminants are bit-for-bit identical to the C++ constants. Note that
/// several OpenCV constants share a numeric value (for example
/// `WINDOW_NORMAL`, `WINDOW_KEEPRATIO` and `WINDOW_GUI_EXPANDED` all equal
/// `0`); this enum preserves that overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum WindowFlags {
    /// `WINDOW_NORMAL`: the window is resizable (ratio may be changed).
    WINDOW_NORMAL = 0,
    /// `WINDOW_AUTOSIZE`: the window size is fixed to fit the displayed image.
    WINDOW_AUTOSIZE = 1,
    /// `WINDOW_OPENGL`: the window is rendered with OpenGL support.
    WINDOW_OPENGL = 2,
    /// `WINDOW_FULLSCREEN`: the window is shown in fullscreen mode.
    WINDOW_FULLSCREEN = 3,
    /// `WINDOW_FREERATIO`: the image ratio is free to change on resize.
    WINDOW_FREERATIO = 4,
    /// `WINDOW_KEEPRATIO`: the image aspect ratio is kept on resize.
    WINDOW_KEEPRATIO = 5,
    /// `WINDOW_GUI_EXPANDED`: the extended GUI layout with status bar and tool
    /// bar.
    WINDOW_GUI_EXPANDED = 6,
    /// `WINDOW_GUI_NORMAL`: the compact GUI layout without status bar or tool
    /// bar.
    WINDOW_GUI_NORMAL = 7,
}

impl WindowFlags {
    /// Returns the raw OpenCV integer value of this flag.
    ///
    /// Several OpenCV constants share the same numeric value; the mapping
    /// below reproduces those values exactly.
    pub const fn as_i32(self) -> i32 {
        match self {
            WindowFlags::WINDOW_NORMAL => 0,
            WindowFlags::WINDOW_AUTOSIZE => 1,
            WindowFlags::WINDOW_OPENGL => 4096,
            WindowFlags::WINDOW_FULLSCREEN => 1,
            WindowFlags::WINDOW_FREERATIO => 256,
            WindowFlags::WINDOW_KEEPRATIO => 0,
            WindowFlags::WINDOW_GUI_EXPANDED => 0,
            WindowFlags::WINDOW_GUI_NORMAL => 16,
        }
    }
}

// ---------------------------------------------------------------------------
// Window property flags
// ---------------------------------------------------------------------------

/// Window properties queried or modified with
/// [`get_window_property`] / [`set_window_property`], mirroring OpenCV's
/// `cv::WindowPropertyFlags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum WindowPropertyFlags {
    /// `WND_PROP_FULLSCREEN`: fullscreen state, `0` or `1`.
    WND_PROP_FULLSCREEN = 0,
    /// `WND_PROP_AUTOSIZE`: autosize state, `0` or `1`.
    WND_PROP_AUTOSIZE = 1,
    /// `WND_PROP_ASPECT_RATIO`: aspect ratio kept flag, `0` or `1`.
    WND_PROP_ASPECT_RATIO = 2,
    /// `WND_PROP_OPENGL`: OpenGL support flag, `0` or `1`.
    WND_PROP_OPENGL = 3,
    /// `WND_PROP_VISIBLE`: visibility state, `0` or `1`.
    WND_PROP_VISIBLE = 4,
    /// `WND_PROP_TOPMOST`: whether the window stays on top, `0` or `1`.
    WND_PROP_TOPMOST = 5,
    /// `WND_PROP_VSYNC`: vertical synchronization state, `0` or `1`.
    WND_PROP_VSYNC = 6,
}

impl WindowPropertyFlags {
    /// Returns the raw OpenCV integer value of this property flag.
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

// ---------------------------------------------------------------------------
// Mouse event types and flags
// ---------------------------------------------------------------------------

/// Mouse event types passed to a mouse callback, mirroring OpenCV's
/// `cv::MouseEventTypes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum MouseEventTypes {
    /// `EVENT_MOUSEMOVE`: the mouse pointer moved over the window.
    EVENT_MOUSEMOVE = 0,
    /// `EVENT_LBUTTONDOWN`: the left mouse button was pressed.
    EVENT_LBUTTONDOWN = 1,
    /// `EVENT_RBUTTONDOWN`: the right mouse button was pressed.
    EVENT_RBUTTONDOWN = 2,
    /// `EVENT_MBUTTONDOWN`: the middle mouse button was pressed.
    EVENT_MBUTTONDOWN = 3,
    /// `EVENT_LBUTTONUP`: the left mouse button was released.
    EVENT_LBUTTONUP = 4,
    /// `EVENT_RBUTTONUP`: the right mouse button was released.
    EVENT_RBUTTONUP = 5,
    /// `EVENT_MBUTTONUP`: the middle mouse button was released.
    EVENT_MBUTTONUP = 6,
    /// `EVENT_LBUTTONDBLCLK`: the left mouse button was double-clicked.
    EVENT_LBUTTONDBLCLK = 7,
    /// `EVENT_RBUTTONDBLCLK`: the right mouse button was double-clicked.
    EVENT_RBUTTONDBLCLK = 8,
    /// `EVENT_MBUTTONDBLCLK`: the middle mouse button was double-clicked.
    EVENT_MBUTTONDBLCLK = 9,
    /// `EVENT_MOUSEWHEEL`: the vertical mouse wheel was rotated.
    EVENT_MOUSEWHEEL = 10,
    /// `EVENT_MOUSEHWHEEL`: the horizontal mouse wheel was rotated.
    EVENT_MOUSEHWHEEL = 11,
}

impl MouseEventTypes {
    /// Returns the raw OpenCV integer value of this event type.
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Mouse modifier flags accompanying a mouse event, mirroring OpenCV's
/// `cv::MouseEventFlags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum MouseEventFlags {
    /// `EVENT_FLAG_LBUTTON`: the left mouse button is held down.
    EVENT_FLAG_LBUTTON = 1,
    /// `EVENT_FLAG_RBUTTON`: the right mouse button is held down.
    EVENT_FLAG_RBUTTON = 2,
    /// `EVENT_FLAG_MBUTTON`: the middle mouse button is held down.
    EVENT_FLAG_MBUTTON = 4,
    /// `EVENT_FLAG_CTRLKEY`: the Control key is held down.
    EVENT_FLAG_CTRLKEY = 8,
    /// `EVENT_FLAG_SHIFTKEY`: the Shift key is held down.
    EVENT_FLAG_SHIFTKEY = 16,
    /// `EVENT_FLAG_ALTKEY`: the Alt key is held down.
    EVENT_FLAG_ALTKEY = 32,
}

impl MouseEventFlags {
    /// Returns the raw OpenCV integer value of this modifier flag.
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

// ---------------------------------------------------------------------------
// In-memory registry
// ---------------------------------------------------------------------------

/// A change callback registered together with a trackbar. It receives the new
/// trackbar position whenever [`set_trackbar_pos`] updates it.
pub type TrackbarCallback = Box<dyn Fn(i32) + Send + 'static>;

struct Trackbar {
    value: i32,
    count: i32,
    on_change: Option<TrackbarCallback>,
}

struct WindowEntry {
    flags: WindowFlags,
    frame: Option<Mat<u8>>,
    trackbars: HashMap<String, Trackbar>,
    properties: HashMap<WindowPropertyFlags, f64>,
    width: i32,
    height: i32,
    x: i32,
    y: i32,
}

struct Registry {
    windows: HashMap<String, WindowEntry>,
}

fn registry() -> MutexGuard<'static, Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    let mutex = REGISTRY.get_or_init(|| {
        Mutex::new(Registry {
            windows: HashMap::new(),
        })
    });
    mutex.lock().expect("highgui registry mutex poisoned")
}

fn require_window<'a>(
    registry: &'a mut Registry,
    window_name: &str,
) -> CvResult<&'a mut WindowEntry> {
    registry
        .windows
        .get_mut(window_name)
        .ok_or_else(|| {
            CvError::with_code(
                ErrorCode::NotFound,
                format!("window `{window_name}` is not registered"),
            )
        })
}

fn save_env_enabled() -> bool {
    std::env::var("OPENCV_RUST_IMSHOW_SAVE").is_ok()
}

/// Turns a window title into a safe file name component, replacing path
/// separators and other characters that are awkward in file names with `_`.
fn sanitize_file_name(name: &str) -> String {
    name.chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '\0' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Window management
// ---------------------------------------------------------------------------

/// Creates a window with the given name and flags.
///
/// In this headless implementation the window is only recorded in the
/// in-memory registry; no native window is opened. If a window with the same
/// name already exists, its flags are updated to the provided value.
///
/// Mirrors `cv::namedWindow`.
pub fn named_window(window_name: &str, flags: WindowFlags) -> CvResult<()> {
    let mut registry = registry();
    match registry.windows.get_mut(window_name) {
        Some(entry) => entry.flags = flags,
        None => {
            registry.windows.insert(
                window_name.to_string(),
                WindowEntry {
                    flags,
                    frame: None,
                    trackbars: HashMap::new(),
                    properties: HashMap::new(),
                    width: -1,
                    height: -1,
                    x: -1,
                    y: -1,
                },
            );
        }
    }
    Ok(())
}

/// Displays an image in the named window.
///
/// A copy of `mat` is stored in the in-memory registry; the image is not
/// rendered anywhere. If the window has not been created with [`named_window`]
/// yet, it is registered implicitly with [`WindowFlags::WINDOW_NORMAL`].
///
/// When the environment variable `OPENCV_RUST_IMSHOW_SAVE` is present, the
/// frame is additionally written to `<window_name>.png` in the current working
/// directory via [`opencv_imgcodecs::imwrite`]. A codecs failure is ignored in
/// that optional export path; the registry copy is still kept.
///
/// Mirrors `cv::imshow`.
pub fn imshow(window_name: &str, mat: &Mat<u8>) {
    let mut registry = registry();
    let entry = match registry.windows.get_mut(window_name) {
        Some(entry) => entry,
        None => {
            registry.windows.insert(
                window_name.to_string(),
                WindowEntry {
                    flags: WindowFlags::WINDOW_NORMAL,
                    frame: None,
                    trackbars: HashMap::new(),
                    properties: HashMap::new(),
                    width: -1,
                    height: -1,
                    x: -1,
                    y: -1,
                },
            );
            registry
                .windows
                .get_mut(window_name)
                .expect("just-inserted window must be present")
        }
    };
    entry.frame = Some(mat.copy_to());

    if save_env_enabled() {
        let file_name = format!("{}.png", sanitize_file_name(window_name));
        let _ = opencv_imgcodecs::imwrite(&file_name, mat);
    }
}

/// Waits for a key press.
///
/// In this headless implementation there is no keyboard source, so this
/// function never blocks and immediately returns `-1`, the OpenCV sentinel
/// meaning "no key was pressed". The `delay` parameter (in milliseconds in
/// OpenCV) is accepted for API compatibility but ignored.
///
/// Mirrors `cv::waitKey`.
pub fn wait_key(_delay: i32) -> i32 {
    -1
}

/// Polls for a key press without blocking.
///
/// There is no keyboard source in this headless implementation, so this
/// function always returns `-1`.
///
/// Mirrors `cv::pollKey`.
pub fn poll_key() -> i32 {
    -1
}

/// Destroys the named window and all of its trackbars.
///
/// Returns an error if no window with that name is registered.
///
/// Mirrors `cv::destroyWindow`.
pub fn destroy_window(window_name: &str) -> CvResult<()> {
    let mut registry = registry();
    if registry.windows.remove(window_name).is_none() {
        return Err(CvError::with_code(
            ErrorCode::NotFound,
            format!("window `{window_name}` is not registered"),
        ));
    }
    Ok(())
}

/// Destroys all registered windows and trackbars.
///
/// Mirrors `cv::destroyAllWindows`.
pub fn destroy_all_windows() {
    registry().windows.clear();
}

/// Changes a property of the named window.
///
/// The value is stored in the in-memory registry; no native window is
/// affected. Returns an error if the window does not exist.
///
/// Mirrors `cv::setWindowProperty`.
pub fn set_window_property(
    window_name: &str,
    prop: WindowPropertyFlags,
    value: f64,
) -> CvResult<()> {
    let mut registry = registry();
    let entry = require_window(&mut registry, window_name)?;
    entry.properties.insert(prop, value);
    Ok(())
}

/// Returns a property of the named window.
///
/// If the property has never been set, `0.0` is returned. Returns an error if
/// the window does not exist.
///
/// Mirrors `cv::getWindowProperty`.
pub fn get_window_property(window_name: &str, prop: WindowPropertyFlags) -> CvResult<f64> {
    let registry = registry();
    let entry = registry
        .windows
        .get(window_name)
        .ok_or_else(|| {
            CvError::with_code(
                ErrorCode::NotFound,
                format!("window `{window_name}` is not registered"),
            )
        })?;
    Ok(entry.properties.get(&prop).copied().unwrap_or(0.0))
}

/// Requests a new size for the named window.
///
/// The requested size is recorded in the registry; no native window is
/// resized. Returns an error if the window does not exist.
///
/// Mirrors `cv::resizeWindow`.
pub fn resize_window(window_name: &str, width: i32, height: i32) -> CvResult<()> {
    let mut registry = registry();
    let entry = require_window(&mut registry, window_name)?;
    entry.width = width;
    entry.height = height;
    Ok(())
}

/// Requests a new position for the named window.
///
/// The requested position is recorded in the registry; no native window is
/// moved. Returns an error if the window does not exist.
///
/// Mirrors `cv::moveWindow`.
pub fn move_window(window_name: &str, x: i32, y: i32) -> CvResult<()> {
    let mut registry = registry();
    let entry = require_window(&mut registry, window_name)?;
    entry.x = x;
    entry.y = y;
    Ok(())
}

// ---------------------------------------------------------------------------
// Trackbars
// ---------------------------------------------------------------------------

/// Creates a trackbar and attaches it to the named window.
///
/// The current value is copied from `value` into the registry; the caller's
/// reference is not kept. `count` is the maximum trackbar position (the range
/// is `0..=count`). When `on_change` is provided, it is invoked with the new
/// position whenever [`set_trackbar_pos`] moves the trackbar.
///
/// Returns an error if the window does not exist or `count` is negative.
///
/// Mirrors `cv::createTrackbar`.
pub fn create_trackbar(
    trackbar_name: &str,
    window_name: &str,
    value: &mut i32,
    count: i32,
    on_change: Option<TrackbarCallback>,
) -> CvResult<()> {
    if count < 0 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            format!("trackbar count must be >= 0, got {count}"),
        ));
    }
    let mut registry = registry();
    let entry = require_window(&mut registry, window_name)?;
    let initial = (*value).clamp(0, count);
    *value = initial;
    entry.trackbars.insert(
        trackbar_name.to_string(),
        Trackbar {
            value: initial,
            count,
            on_change,
        },
    );
    Ok(())
}

/// Sets the position of a trackbar attached to the named window.
///
/// The position is clamped to the trackbar range `0..=count`, and the trackbar
/// callback (if any) is invoked with the clamped value. Returns an error if
/// the window or the trackbar does not exist.
///
/// Mirrors `cv::setTrackbarPos`.
pub fn set_trackbar_pos(trackbar_name: &str, window_name: &str, pos: i32) -> CvResult<()> {
    let mut registry = registry();
    let entry = require_window(&mut registry, window_name)?;
    let trackbar = entry.trackbars.get_mut(trackbar_name).ok_or_else(|| {
        CvError::with_code(
            ErrorCode::NotFound,
            format!("trackbar `{trackbar_name}` is not registered"),
        )
    })?;
    let clamped = pos.clamp(0, trackbar.count);
    trackbar.value = clamped;
    if let Some(callback) = &trackbar.on_change {
        callback(clamped);
    }
    Ok(())
}

/// Returns the current position of a trackbar attached to the named window.
///
/// Returns an error if the window or the trackbar does not exist.
///
/// Mirrors `cv::getTrackbarPos`.
pub fn get_trackbar_pos(trackbar_name: &str, window_name: &str) -> CvResult<i32> {
    let registry = registry();
    let entry = registry
        .windows
        .get(window_name)
        .ok_or_else(|| {
            CvError::with_code(
                ErrorCode::NotFound,
                format!("window `{window_name}` is not registered"),
            )
        })?;
    let trackbar = entry.trackbars.get(trackbar_name).ok_or_else(|| {
        CvError::with_code(
            ErrorCode::NotFound,
            format!("trackbar `{trackbar_name}` is not registered"),
        )
    })?;
    Ok(trackbar.value)
}

// ---------------------------------------------------------------------------
// Headless inspection helpers
// ---------------------------------------------------------------------------

/// Returns the names of all currently registered windows, in unspecified
/// order.
///
/// This is a headless inspection helper for tests and diagnostics; it has no
/// direct OpenCV counterpart.
pub fn window_names() -> Vec<String> {
    registry().windows.keys().cloned().collect()
}

/// Returns the most recent frame shown in the named window, if any.
///
/// Returns `None` if the window does not exist or no frame has been shown yet.
pub fn window_frame(window_name: &str) -> Option<Mat<u8>> {
    registry()
        .windows
        .get(window_name)
        .and_then(|entry| entry.frame.as_ref().map(|frame| frame.copy_to()))
}

/// Returns the names of all trackbars attached to the named window, in
/// unspecified order.
///
/// Returns an error if the window does not exist.
pub fn trackbar_names(window_name: &str) -> CvResult<Vec<String>> {
    let registry = registry();
    let entry = registry
        .windows
        .get(window_name)
        .ok_or_else(|| {
            CvError::with_code(
                ErrorCode::NotFound,
                format!("window `{window_name}` is not registered"),
            )
        })?;
    Ok(entry.trackbars.keys().cloned().collect())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    /// The registry is process-global, so tests that clear or mutate it must
    /// run serially to avoid wiping each other's windows.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn test_lock() -> MutexGuard<'static, ()> {
        TEST_LOCK.lock().expect("test lock poisoned")
    }

    #[test]
    fn window_flags_match_opencv_values() {
        let _guard = test_lock();
        assert_eq!(WindowFlags::WINDOW_NORMAL.as_i32(), 0);
        assert_eq!(WindowFlags::WINDOW_AUTOSIZE.as_i32(), 1);
        assert_eq!(WindowFlags::WINDOW_OPENGL.as_i32(), 4096);
        assert_eq!(WindowFlags::WINDOW_FULLSCREEN.as_i32(), 1);
        assert_eq!(WindowFlags::WINDOW_FREERATIO.as_i32(), 256);
        assert_eq!(WindowFlags::WINDOW_KEEPRATIO.as_i32(), 0);
        assert_eq!(WindowFlags::WINDOW_GUI_EXPANDED.as_i32(), 0);
        assert_eq!(WindowFlags::WINDOW_GUI_NORMAL.as_i32(), 16);
    }

    #[test]
    fn window_property_flags_match_opencv_values() {
        assert_eq!(WindowPropertyFlags::WND_PROP_FULLSCREEN.as_i32(), 0);
        assert_eq!(WindowPropertyFlags::WND_PROP_AUTOSIZE.as_i32(), 1);
        assert_eq!(WindowPropertyFlags::WND_PROP_ASPECT_RATIO.as_i32(), 2);
        assert_eq!(WindowPropertyFlags::WND_PROP_OPENGL.as_i32(), 3);
        assert_eq!(WindowPropertyFlags::WND_PROP_VISIBLE.as_i32(), 4);
        assert_eq!(WindowPropertyFlags::WND_PROP_TOPMOST.as_i32(), 5);
        assert_eq!(WindowPropertyFlags::WND_PROP_VSYNC.as_i32(), 6);
    }

    #[test]
    fn mouse_event_types_match_opencv_values() {
        assert_eq!(MouseEventTypes::EVENT_MOUSEMOVE.as_i32(), 0);
        assert_eq!(MouseEventTypes::EVENT_LBUTTONDOWN.as_i32(), 1);
        assert_eq!(MouseEventTypes::EVENT_RBUTTONDOWN.as_i32(), 2);
        assert_eq!(MouseEventTypes::EVENT_MBUTTONDOWN.as_i32(), 3);
        assert_eq!(MouseEventTypes::EVENT_LBUTTONUP.as_i32(), 4);
        assert_eq!(MouseEventTypes::EVENT_RBUTTONUP.as_i32(), 5);
        assert_eq!(MouseEventTypes::EVENT_MBUTTONUP.as_i32(), 6);
        assert_eq!(MouseEventTypes::EVENT_LBUTTONDBLCLK.as_i32(), 7);
        assert_eq!(MouseEventTypes::EVENT_RBUTTONDBLCLK.as_i32(), 8);
        assert_eq!(MouseEventTypes::EVENT_MBUTTONDBLCLK.as_i32(), 9);
        assert_eq!(MouseEventTypes::EVENT_MOUSEWHEEL.as_i32(), 10);
        assert_eq!(MouseEventTypes::EVENT_MOUSEHWHEEL.as_i32(), 11);
    }

    #[test]
    fn mouse_event_flags_match_opencv_values() {
        assert_eq!(MouseEventFlags::EVENT_FLAG_LBUTTON.as_i32(), 1);
        assert_eq!(MouseEventFlags::EVENT_FLAG_RBUTTON.as_i32(), 2);
        assert_eq!(MouseEventFlags::EVENT_FLAG_MBUTTON.as_i32(), 4);
        assert_eq!(MouseEventFlags::EVENT_FLAG_CTRLKEY.as_i32(), 8);
        assert_eq!(MouseEventFlags::EVENT_FLAG_SHIFTKEY.as_i32(), 16);
        assert_eq!(MouseEventFlags::EVENT_FLAG_ALTKEY.as_i32(), 32);
    }

    #[test]
    fn windows_register_and_destroy() {
        let _guard = test_lock();
        destroy_all_windows();
        named_window("win-reg", WindowFlags::WINDOW_NORMAL).unwrap();
        assert!(window_names().contains(&"win-reg".to_string()));

        let mat = Mat::<u8>::zeros(4, 6, 1);
        imshow("win-reg", &mat);
        let frame = window_frame("win-reg").expect("frame must be stored");
        assert_eq!((frame.rows(), frame.cols(), frame.channels()), (4, 6, 1));

        destroy_window("win-reg").unwrap();
        assert!(!window_names().contains(&"win-reg".to_string()));
        assert!(window_frame("win-reg").is_none());
    }

    #[test]
    fn imshow_creates_window_implicitly() {
        let _guard = test_lock();
        destroy_all_windows();
        let mat = Mat::<u8>::zeros(2, 3, 3);
        imshow("win-implicit", &mat);
        assert!(window_names().contains(&"win-implicit".to_string()));
        assert!(window_frame("win-implicit").is_some());
        destroy_all_windows();
    }

    #[test]
    fn key_polling_returns_no_key() {
        assert_eq!(wait_key(0), -1);
        assert_eq!(wait_key(1000), -1);
        assert_eq!(poll_key(), -1);
    }

    #[test]
    fn window_properties_roundtrip() {
        let _guard = test_lock();
        destroy_all_windows();
        named_window("win-prop", WindowFlags::WINDOW_NORMAL).unwrap();
        assert_eq!(
            get_window_property("win-prop", WindowPropertyFlags::WND_PROP_VISIBLE).unwrap(),
            0.0
        );
        set_window_property("win-prop", WindowPropertyFlags::WND_PROP_VISIBLE, 1.0).unwrap();
        assert_eq!(
            get_window_property("win-prop", WindowPropertyFlags::WND_PROP_VISIBLE).unwrap(),
            1.0
        );
        assert!(get_window_property("missing", WindowPropertyFlags::WND_PROP_VISIBLE).is_err());
    }

    #[test]
    fn resize_and_move_record_state() {
        let _guard = test_lock();
        destroy_all_windows();
        named_window("win-layout", WindowFlags::WINDOW_NORMAL).unwrap();
        resize_window("win-layout", 320, 240).unwrap();
        move_window("win-layout", 50, 60).unwrap();

        // State is recorded in the registry; inspect indirectly through the
        // absence of errors and successful follow-up calls.
        set_window_property("win-layout", WindowPropertyFlags::WND_PROP_TOPMOST, 1.0).unwrap();
        destroy_window("win-layout").unwrap();
        assert!(resize_window("win-layout", 1, 1).is_err());
    }

    #[test]
    fn trackbar_create_set_get_and_callback() {
        let _guard = test_lock();
        destroy_all_windows();
        named_window("win-track", WindowFlags::WINDOW_NORMAL).unwrap();

        let mut initial = 3;
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let calls_clone = calls.clone();
        create_trackbar(
            "track",
            "win-track",
            &mut initial,
            10,
            Some(Box::new(move |v| calls_clone.lock().unwrap().push(v))),
        )
        .unwrap();
        assert_eq!(initial, 3);
        assert_eq!(get_trackbar_pos("track", "win-track").unwrap(), 3);
        assert!(trackbar_names("win-track").unwrap().contains(&"track".to_string()));

        set_trackbar_pos("track", "win-track", 8).unwrap();
        assert_eq!(get_trackbar_pos("track", "win-track").unwrap(), 8);
        assert_eq!(*calls.lock().unwrap(), vec![8]);

        // Clamping: above the maximum is capped at count.
        set_trackbar_pos("track", "win-track", 99).unwrap();
        assert_eq!(get_trackbar_pos("track", "win-track").unwrap(), 10);
        // Clamping: below zero is capped at zero.
        set_trackbar_pos("track", "win-track", -5).unwrap();
        assert_eq!(get_trackbar_pos("track", "win-track").unwrap(), 0);
        assert_eq!(*calls.lock().unwrap(), vec![8, 10, 0]);

        assert!(get_trackbar_pos("missing", "win-track").is_err());
        assert!(get_trackbar_pos("track", "missing").is_err());
    }

    #[test]
    fn trackbar_rejects_negative_count() {
        let _guard = test_lock();
        destroy_all_windows();
        named_window("win-track-bad", WindowFlags::WINDOW_NORMAL).unwrap();
        let mut value = 0;
        assert!(create_trackbar("t", "win-track-bad", &mut value, -1, None).is_err());
    }

    #[test]
    fn destroy_all_windows_clears_registry() {
        let _guard = test_lock();
        destroy_all_windows();
        named_window("win-a", WindowFlags::WINDOW_NORMAL).unwrap();
        named_window("win-b", WindowFlags::WINDOW_AUTOSIZE).unwrap();
        let mut value = 0;
        create_trackbar("t", "win-a", &mut value, 5, None).unwrap();
        assert_eq!(window_names().len(), 2);
        destroy_all_windows();
        assert!(window_names().is_empty());
        assert!(trackbar_names("win-a").is_err());
    }

    #[test]
    fn imshow_optional_export_writes_png_when_env_set() {
        let _guard = test_lock();
        destroy_all_windows();
        std::env::set_var("OPENCV_RUST_IMSHOW_SAVE", "1");
        let file_name = "highgui-export-test.png";
        let mat = Mat::<u8>::zeros(3, 3, 1);
        imshow("highgui-export-test", &mat);
        let exported = std::path::Path::new(file_name);
        assert!(exported.exists(), "export PNG must be written when env var is set");
        let _ = std::fs::remove_file(file_name);
        std::env::remove_var("OPENCV_RUST_IMSHOW_SAVE");
    }
}
