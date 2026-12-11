import cv2
import numpy as np

def detect_parent_gel(image_rgb, center, radius, scale, chrominance_offset=6.0, max_dish_radius_frac=0.75):
    """
    Identifies the single primary parent hydrogel specimen placed in the dish at t=0.
    Returns: parent_dict or None
    """
    h, w = image_rgb.shape[:2]
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
    
    # Restrict search to central basin (<= 75% of dish radius) where specimen starts
    central_mask = dist_from_center < (radius * max_dish_radius_frac)
    valid_dish_mask = dist_from_center < (radius * 0.85)
    
    image_float = image_rgb.astype(np.float32)
    b_minus_r = image_float[:, :, 2] - image_float[:, :, 0]
    
    bg_median = float(np.median(b_minus_r[valid_dish_mask]))
    thresh = bg_median - chrominance_offset
    
    # Shadow filter: exclude dark purple/blue-cast shadows adjacent to gel boundaries
    lab_float = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a_star = lab_float[:, :, 1]
    g_minus_b = image_float[:, :, 1] - image_float[:, :, 0]
    is_shadow = (a_star > 135.5) | (g_minus_b < -12.0)
    
    fg_mask = (b_minus_r < thresh) & central_mask & (~is_shadow)
    fg_uint8 = fg_mask.astype(np.uint8) * 255
    
    # Scale-aware morphology to smooth cracks and eliminate optical artifacts
    kernel_size = max(5, int(scale * 0.40)) | 1
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(fg_uint8, cv2.MORPH_CLOSE, kernel_close)
    
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    
    best_id = -1
    max_area = 0
    min_parent_area_px = int(5.0 * (scale ** 2))
    
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > max_area and area >= min_parent_area_px:
            max_area = area
            best_id = i
            
    if best_id == -1:
        return None
        
    comp_mask = (labels == best_id).astype(np.uint8)
    contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    
    # Color signature of parent gel
    gel_bmr = b_minus_r[comp_mask > 0]
    mean_bmr = float(np.mean(gel_bmr))
    std_bmr = float(np.std(gel_bmr))
    
    # HSV signature (Hue & Saturation)
    image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    mean_hue = float(np.mean(image_hsv[:, :, 0][comp_mask > 0]))
    mean_sat = float(np.mean(image_hsv[:, :, 1][comp_mask > 0]))
    
    area_mm2 = max_area / (scale ** 2)
    perimeter = cv2.arcLength(cnt, True)
    circularity = 4 * np.pi * (max_area / (perimeter * perimeter)) if perimeter > 0 else 0
    
    return {
        'id': 1,
        'label': 'Parent Gel',
        'area_px': int(max_area),
        'area_mm2': float(area_mm2),
        'centroid': (float(centroids[best_id][0]), float(centroids[best_id][1])),
        'contour': cnt,
        'bbox': stats[best_id, :4].tolist(),
        'circularity': float(circularity),
        'color_mean': mean_bmr,
        'color_std': std_bmr,
        'mean_hue': mean_hue,
        'mean_sat': mean_sat,
        'bg_median': bg_median
    }

def segment_fragments(image_rgb, center, radius, scale, min_area_mm2=3.0, chrominance_offset=6.0, 
                      max_dish_radius_frac=0.78, parent_gel=None, previous_pieces_count=None, max_new_pieces=2,
                      expected_seeds=None):
    """
    Segments genuine hydrogel fragments, filtering out optical reflections, edge caustics, and noise.
    Enforces that each rupture event produces at most 1 or 2 new daughter pieces.
    If expected_seeds is provided, separates contacting/coalesced fragments using watershed.
    """
    h, w = image_rgb.shape[:2]
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
    
    # 1. Annular Rim Guard: Exclude curved liquid meniscus & dish bevel (r > max_dish_radius_frac)
    valid_mask = dist_from_center < (radius * max_dish_radius_frac)
    
    image_float = image_rgb.astype(np.float32)
    b_minus_r = image_float[:, :, 2] - image_float[:, :, 0]
    
    bg_median = float(np.median(b_minus_r[valid_mask]))
    thresh = bg_median - chrominance_offset
    
    # Shadow filter: exclude dark purple/blue-cast shadows adjacent to gel boundaries
    lab_float = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a_star = lab_float[:, :, 1]
    g_minus_b = image_float[:, :, 1] - image_float[:, :, 0]
    is_shadow = (a_star > 135.5) | (g_minus_b < -12.0)
    
    fg_mask = (b_minus_r < thresh) & valid_mask & (~is_shadow)
    fg_uint8 = fg_mask.astype(np.uint8) * 255
    
    # 2. Scale-aware morphological cleaning without bridging thin cracks
    # Keep closing kernel minimal (3x3) to prevent fusing adjacent cleaved pieces
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(fg_uint8, cv2.MORPH_CLOSE, kernel_close)
    
    kernel_open_size = max(3, int(scale * 0.15)) | 1
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_open_size, kernel_open_size))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)
    
    # Anti-coalescence: If tracked fragment seeds are provided, separate contacting pieces
    if expected_seeds and len(expected_seeds) >= 2:
        from gelvision.core.tracker import separate_coalesced_mask
        opened = separate_coalesced_mask(opened, expected_seeds)
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    
    # Convert physical area threshold to pixels
    min_area_px = int(min_area_mm2 * (scale ** 2))
    
    image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    
    candidates = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area_px:
            continue
            
        comp_mask = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(cnt, True)
        circularity = 4 * np.pi * (area / (perimeter * perimeter)) if perimeter > 0 else 0
        
        # Reject micro-bubbles: perfectly circular (>0.92) and small (< 5 mm^2)
        if circularity > 0.92 and (area / (scale**2)) < 5.0:
            continue
            
        # 3. Color & Saturation Gating (Swelling-Aware):
        # Swollen hydrogels absorb solvent and become dilute (saturation drops to ~20-35)
        # Glare and shadows remain achromatic (< 15 / 255)
        comp_s = image_hsv[:, :, 1][comp_mask > 0]
        med_sat = float(np.median(comp_s))
        if med_sat < 18:
            continue
            
        # Chrominance consistency check (gentle threshold to preserve pale swollen gel)
        comp_bmr = np.median(b_minus_r[comp_mask > 0])
        if comp_bmr > (bg_median - 0.5):
            continue
            
        area_mm2 = area / (scale ** 2)
        candidates.append({
            'area_px': int(area),
            'area_mm2': float(area_mm2),
            'centroid': (float(centroids[i][0]), float(centroids[i][1])),
            'bbox': stats[i, :4].tolist(),
            'contour': cnt,
            'circularity': float(circularity),
            'median_sat': med_sat
        })
        
    # Sort descending by area (dominant hydrogel pieces first)
    candidates.sort(key=lambda f: f['area_mm2'], reverse=True)
    
    # 4. Strict Rupture Kinematics Enforcement (ΔN <= 2):
    # Only 1 or 2 new pieces can appear per rupture event
    if previous_pieces_count is not None and previous_pieces_count >= 1:
        max_allowed_pieces = previous_pieces_count + max_new_pieces
        confirmed = candidates[:max_allowed_pieces]
    else:
        confirmed = candidates
        
    # Assign clean chronological / hierarchical fragment IDs
    fragments = []
    for idx, c in enumerate(confirmed):
        c['id'] = idx + 1
        fragments.append(c)
        
    return fragments, opened
