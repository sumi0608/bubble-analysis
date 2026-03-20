import os
import glob
import csv
import cv2
import numpy as np

input_dir = "input_images"
output_dir = "results"

overlay_dir = os.path.join(output_dir, "overlays_log")
debug_dir = os.path.join(output_dir, "debug_log")
center_dir = os.path.join(output_dir, "centers")

os.makedirs(output_dir, exist_ok=True)
os.makedirs(overlay_dir, exist_ok=True)
os.makedirs(debug_dir, exist_ok=True)
os.makedirs(center_dir, exist_ok=True)


def largest_centered_contour(contours, img_shape):
    h, w = img_shape
    cx_img, cy_img = w / 2, h / 2

    best = None
    best_score = -1e18

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue

        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        dist = np.sqrt((cx - cx_img) ** 2 + (cy - cy_img) ** 2)

        perimeter = cv2.arcLength(cnt, True)
        circularity = 0
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)

        score = area + 50000 * circularity - 400 * dist

        if score > best_score:
            best_score = score
            best = cnt

    return best


def detect_outer_disk(gray):
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    cnt = largest_centered_contour(contours, gray.shape)
    if cnt is None:
        return None, None

    (x, y), r = cv2.minEnclosingCircle(cnt)
    x, y, r = int(x), int(y), int(r)

    mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.circle(mask, (x, y), r, 255, -1)

    return mask, (x, y, r)


def detect_center_hole(gray, outer_info):
    x0, y0, r0 = outer_info

    search_r = int(r0 * 0.22)

    x1 = max(0, x0 - search_r)
    y1 = max(0, y0 - search_r)
    x2 = min(gray.shape[1], x0 + search_r)
    y2 = min(gray.shape[0], y0 + search_r)

    crop = gray[y1:y2, x1:x2]
    blur = cv2.GaussianBlur(crop, (7, 7), 0)

    _, th_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(th_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    cx_crop = crop.shape[1] / 2
    cy_crop = crop.shape[0] / 2

    best = None
    best_score = 1e18

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 20:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue

        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        dist = np.sqrt((cx - cx_crop) ** 2 + (cy - cy_crop) ** 2)
        if dist < best_score:
            best_score = dist
            best = cnt

    if best is None:
        return None, None

    (cx, cy), cr = cv2.minEnclosingCircle(best)
    cx = int(x1 + cx)
    cy = int(y1 + cy)
    cr = int(cr * 1.25)

    hole_mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.circle(hole_mask, (cx, cy), cr, 255, -1)

    return hole_mask, (cx, cy, cr)


def make_valid_region(gray, roi_mask, hole_mask, outer_info):
    valid = roi_mask.copy()

    if hole_mask is not None:
        valid = cv2.bitwise_and(valid, cv2.bitwise_not(hole_mask))

    _, _, r0 = outer_info
    edge_margin = max(6, int(r0 * 0.03))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * edge_margin + 1, 2 * edge_margin + 1)
    )
    valid = cv2.erode(valid, kernel, iterations=1)
    return valid


def enhance_for_blob(gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)
    return enhanced


def multiscale_log_response(gray_enhanced, valid_region):
    """
    반지름 1 px부터 대응하기 위한 LoG scale-space
    작은 dark blob 중심에 강하게 반응하도록
    """
    img = gray_enhanced.astype(np.float32) / 255.0

    # dark blob 검출을 위해 반전
    img_inv = 1.0 - img

    sigmas = [0.8, 1.1, 1.5, 2.0, 2.8, 3.5]
    response_stack = []

    for sigma in sigmas:
        blur = cv2.GaussianBlur(img_inv, (0, 0), sigmaX=sigma, sigmaY=sigma)
        lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=3)

        # scale normalization
        resp = (sigma ** 2) * np.abs(lap)

        resp[valid_region == 0] = 0
        response_stack.append(resp)

    stack = np.stack(response_stack, axis=0)
    max_resp = np.max(stack, axis=0)
    best_scale_idx = np.argmax(stack, axis=0)

    return max_resp, best_scale_idx, sigmas


def detect_blob_centers(max_resp, best_scale_idx, sigmas, valid_region):
    vals = max_resp[valid_region > 0]
    if len(vals) == 0:
        return [], np.zeros_like(valid_region)

    # 1 px급까지 잡기 위해 threshold 낮게
    thr = np.percentile(vals, 92)

    candidate = np.zeros_like(max_resp, dtype=np.uint8)
    candidate[(max_resp >= thr) & (valid_region > 0)] = 255

    # local maxima 추출
    kernel = np.ones((3, 3), np.uint8)
    dil = cv2.dilate(max_resp, kernel)
    local_max = (max_resp >= dil - 1e-12)
    local_max = local_max.astype(np.uint8) * 255

    peaks = cv2.bitwise_and(candidate, local_max)
    peaks = cv2.bitwise_and(peaks, valid_region)

    ys, xs = np.where(peaks > 0)

    centers = []
    center_map = np.zeros_like(valid_region)

    for y, x in zip(ys, xs):
        scale_idx = int(best_scale_idx[y, x])
        sigma = sigmas[scale_idx]

        # blob 반지름 근사
        radius = max(1, int(np.sqrt(2) * sigma))

        centers.append((int(x), int(y), int(radius), float(max_resp[y, x])))
        center_map[y, x] = 255

    # 너무 가까운 peak 중복 제거
    centers = sorted(centers, key=lambda t: t[3], reverse=True)

    filtered = []
    occupied = np.zeros_like(valid_region, dtype=np.uint8)

    for x, y, r, score in centers:
        rr = max(2, r + 1)

        y1 = max(0, y - rr)
        y2 = min(valid_region.shape[0], y + rr + 1)
        x1 = max(0, x - rr)
        x2 = min(valid_region.shape[1], x + rr + 1)

        if np.any(occupied[y1:y2, x1:x2] > 0):
            continue

        filtered.append((x, y, r, score))
        cv2.circle(occupied, (x, y), rr, 255, -1)

    final_center_map = np.zeros_like(valid_region)
    for x, y, r, _ in filtered:
        final_center_map[y, x] = 255

    return filtered, final_center_map, thr


def make_overlay(original, outer_info, hole_info, centers):
    overlay = original.copy()

    if outer_info is not None:
        x, y, r = outer_info
        cv2.circle(overlay, (x, y), r, (255, 0, 0), 2)

    if hole_info is not None:
        x, y, r = hole_info
        cv2.circle(overlay, (x, y), r, (0, 0, 255), 2)

    for x, y, r, _ in centers:
        cv2.circle(overlay, (x, y), r, (0, 255, 0), 1)
        cv2.circle(overlay, (x, y), 1, (0, 255, 255), -1)

    return overlay


def calculate_metrics(valid_region, centers):
    valid_area = np.count_nonzero(valid_region)
    bubble_count = len(centers)

    radii = [c[2] for c in centers]
    scores = [c[3] for c in centers]

    mean_radius = float(np.mean(radii)) if radii else 0.0
    median_radius = float(np.median(radii)) if radii else 0.0
    mean_score = float(np.mean(scores)) if scores else 0.0
    density = bubble_count / valid_area if valid_area > 0 else 0.0

    return {
        "valid_area_px": int(valid_area),
        "bubble_count": int(bubble_count),
        "bubble_density_per_px": float(density),
        "mean_radius_px": float(mean_radius),
        "median_radius_px": float(median_radius),
        "mean_response": float(mean_score),
    }


def process_image(image_path):
    filename = os.path.basename(image_path)
    stem, _ = os.path.splitext(filename)

    img = cv2.imread(image_path)
    if img is None:
        print("이미지를 읽지 못했습니다:", image_path)
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    roi_mask, outer_info = detect_outer_disk(gray)
    if roi_mask is None:
        print("원판 ROI 검출 실패:", filename)
        return None

    hole_mask, hole_info = detect_center_hole(gray, outer_info)
    valid_region = make_valid_region(gray, roi_mask, hole_mask, outer_info)
    enhanced = enhance_for_blob(gray)

    max_resp, best_scale_idx, sigmas = multiscale_log_response(enhanced, valid_region)
    centers, center_map, thr = detect_blob_centers(max_resp, best_scale_idx, sigmas, valid_region)

    overlay = make_overlay(img, outer_info, hole_info, centers)
    metrics = calculate_metrics(valid_region, centers)

    # debug 저장
    resp_norm = cv2.normalize(max_resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    cv2.imwrite(os.path.join(overlay_dir, f"{stem}_overlay.png"), overlay)
    cv2.imwrite(os.path.join(center_dir, f"{stem}_centers.png"), center_map)
    cv2.imwrite(os.path.join(debug_dir, f"{stem}_valid_region.png"), valid_region)
    cv2.imwrite(os.path.join(debug_dir, f"{stem}_enhanced.png"), enhanced)
    cv2.imwrite(os.path.join(debug_dir, f"{stem}_log_response.png"), resp_norm)

    result = {"filename": filename, "threshold_percentile_value": float(thr)}
    result.update(metrics)
    return result


image_paths = []
for ext in ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]:
    image_paths.extend(glob.glob(os.path.join(input_dir, ext)))

image_paths = sorted(image_paths)

print("찾은 이미지 개수:", len(image_paths))

all_results = []

for image_path in image_paths:
    print("처리 중:", image_path)
    result = process_image(image_path)
    if result is not None:
        all_results.append(result)
        print("완료:", result["filename"], "| bubbles =", result["bubble_count"])

if all_results:
    csv_path = os.path.join(output_dir, "summary_log.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

print("전체 완료")