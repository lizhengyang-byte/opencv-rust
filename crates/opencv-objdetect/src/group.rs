//! Rectangle grouping, ported from `modules/objdetect/src/cascadedetect.cpp`.
//!
//! Detectors report many heavily overlapping windows for one object.
//! [`group_rectangles`] merges such windows into one averaged rectangle,
//! matching OpenCV's `cv::groupRectangles` semantics.

use opencv_core::Rect;

/// Group heavily overlapping rectangles.
///
/// Rectangles are scanned in their input order. For every ungrouped rectangle
/// `r`, all not-yet-grouped rectangles `q` satisfying the relative-size and
/// relative-position tolerance are collected:
///
/// * `|r.x - q.x| <= eps * r.width`
/// * `|r.y - q.y| <= eps * r.height`
/// * `|r.width - q.width| <= eps * r.width`
/// * `|r.height - q.height| <= eps * r.height`
///
/// If the collected group contains at least `group_threshold` rectangles, the
/// group is replaced by the element-wise average of its members; otherwise the
/// members are left ungrouped and dropped from the result.
///
/// # Arguments
/// * `rects` — input rectangles, replaced in place by the grouped result.
/// * `group_threshold` — minimum group size required to emit an averaged
///   rectangle. A value `<= 1` disables grouping (the list is returned
///   unchanged), matching OpenCV.
/// * `eps` — relative tolerance (OpenCV default `0.2`).
pub fn group_rectangles(rects: &mut Vec<Rect<i32>>, group_threshold: i32, eps: f64) {
    if group_threshold <= 1 || rects.is_empty() {
        return;
    }
    let n = rects.len();
    let mut grouped = vec![false; n];
    let mut out: Vec<Rect<i32>> = Vec::new();

    for i in 0..n {
        if grouped[i] {
            continue;
        }
        let ri = rects[i];
        let tol_x = eps * ri.width as f64;
        let tol_y = eps * ri.height as f64;

        let mut members: Vec<usize> = Vec::new();
        for j in 0..n {
            if grouped[j] {
                continue;
            }
            let rj = rects[j];
            let dx = (ri.x - rj.x).abs() as f64;
            let dy = (ri.y - rj.y).abs() as f64;
            let dw = (ri.width - rj.width).abs() as f64;
            let dh = (ri.height - rj.height).abs() as f64;
            if dx <= tol_x && dy <= tol_y && dw <= tol_x && dh <= tol_y {
                members.push(j);
            }
        }

        if members.len() >= group_threshold as usize {
            let mut sx = 0i64;
            let mut sy = 0i64;
            let mut sw = 0i64;
            let mut sh = 0i64;
            for &j in &members {
                grouped[j] = true;
                sx += rects[j].x as i64;
                sy += rects[j].y as i64;
                sw += rects[j].width as i64;
                sh += rects[j].height as i64;
            }
            let k = members.len() as i64;
            out.push(Rect::new(
                (sx / k) as i32,
                (sy / k) as i32,
                (sw / k) as i32,
                (sh / k) as i32,
            ));
        } else {
            // Ungrouped members are not emitted, as in OpenCV.
            for &j in &members {
                grouped[j] = true;
            }
        }
    }

    *rects = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_overlapping_windows() {
        let mut rects = vec![
            Rect::new(10, 10, 40, 40),
            Rect::new(11, 10, 40, 40),
            Rect::new(9, 11, 41, 40),
            Rect::new(200, 200, 40, 40),
        ];
        group_rectangles(&mut rects, 3, 0.2);
        assert_eq!(rects.len(), 1);
        assert_eq!(rects[0], Rect::new(10, 10, 40, 40));
    }

    #[test]
    fn small_groups_are_dropped() {
        let mut rects = vec![Rect::new(10, 10, 40, 40), Rect::new(11, 10, 40, 40)];
        group_rectangles(&mut rects, 3, 0.2);
        assert!(rects.is_empty());
    }

    #[test]
    fn threshold_one_disables_grouping() {
        let mut rects = vec![Rect::new(10, 10, 40, 40), Rect::new(11, 10, 40, 40)];
        group_rectangles(&mut rects, 1, 0.2);
        assert_eq!(rects.len(), 2);
    }
}
