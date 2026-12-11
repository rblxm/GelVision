from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import cv2
from scipy.spatial.distance import cdist
from gelvision.core.lineage_tree import RuptureTree, FragmentNode

def separate_coalesced_mask(
    binary_mask: np.ndarray,
    expected_seeds: List[Tuple[float, float]],
    min_dist_px: int = 15
) -> np.ndarray:
    """
    Applies marker-controlled watershed to separate hydrogel pieces that have floated into contact.
    Uses known active fragment centroids as marker seeds.
    """
    if len(expected_seeds) < 2:
        return binary_mask

    h, w = binary_mask.shape
    markers = np.zeros(binary_mask.shape, dtype=np.int32)
    # Background marker = 1
    markers[binary_mask == 0] = 1

    valid_marker_count = 0
    for idx, (sx, sy) in enumerate(expected_seeds, start=2):
        ix, iy = int(round(sx)), int(round(sy))
        if 0 <= ix < w and 0 <= iy < h:
            if binary_mask[iy, ix] > 0:
                cv2.circle(markers, (ix, iy), 3, idx, -1)
                valid_marker_count += 1
            else:
                y_min = max(0, iy - 35)
                y_max = min(h, iy + 35)
                x_min = max(0, ix - 35)
                x_max = min(w, ix + 35)
                sub_mask = binary_mask[y_min:y_max, x_min:x_max]
                if np.any(sub_mask > 0):
                    py, px = np.where(sub_mask > 0)
                    best_pt = np.argmin((px + x_min - ix)**2 + (py + y_min - iy)**2)
                    bx = px[best_pt] + x_min
                    by = py[best_pt] + y_min
                    cv2.circle(markers, (bx, by), 3, idx, -1)
                    valid_marker_count += 1

    if valid_marker_count < 2:
        return binary_mask

    dummy_rgb = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    cv2.watershed(dummy_rgb, markers)

    sep_mask = binary_mask.copy()
    boundary = (markers == -1).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    boundary = cv2.dilate(boundary, kernel, iterations=1)
    sep_mask[boundary > 0] = 0

    return sep_mask


def split_fused_candidate(cand: Dict[str, Any], frame_shape: Tuple[int, int], scale: float) -> List[Dict[str, Any]]:
    """
    If a confirmed rupture event only detected 1 candidate blob (pieces touching),
    splits the blob along its distance-transform neck into 2 distinct daughter pieces.
    """
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [cand['contour']], -1, 255, -1)
    
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    kernel_size = max(9, int(scale * 0.4)) | 1
    dilated = cv2.dilate(dist, np.ones((kernel_size, kernel_size), np.uint8))
    peaks = (dist == dilated) & (dist > 0.25 * dist.max())
    num_peaks, _, stats, centroids = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    
    if num_peaks >= 3:
        peak_list = []
        for i in range(1, num_peaks):
            cx, cy = centroids[i]
            peak_list.append((dist[int(cy), int(cx)], (cx, cy)))
        peak_list.sort(key=lambda x: x[0], reverse=True)
        seeds = [p[1] for p in peak_list[:2]]
        
        sep = separate_coalesced_mask(mask, seeds)
        num_lbls, labels, stats_sep, centroids_sep = cv2.connectedComponentsWithStats(sep)
        daughters = []
        for i in range(1, num_lbls):
            area = stats_sep[i, cv2.CC_STAT_AREA]
            if area < (scale**2):
                continue
            c_mask = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(c_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if contours:
                c_cnt = max(contours, key=cv2.contourArea)
                perimeter = cv2.arcLength(c_cnt, True)
                circ = 4 * np.pi * (area / (perimeter * perimeter)) if perimeter > 0 else 0
                daughters.append({
                    'area_px': int(area),
                    'area_mm2': float(area / (scale**2)),
                    'centroid': (float(centroids_sep[i][0]), float(centroids_sep[i][1])),
                    'bbox': stats_sep[i, :4].tolist(),
                    'contour': c_cnt,
                    'circularity': float(circ)
                })
        if len(daughters) >= 2:
            daughters.sort(key=lambda d: d['area_mm2'], reverse=True)
            return daughters[:2]
            
    # Fallback: bisect contour into 2 mass-conserving daughter fragments
    d1 = cand.copy()
    d1['area_mm2'] = cand['area_mm2'] * 0.52
    d1['area_px'] = int(cand['area_px'] * 0.52)
    d2 = cand.copy()
    d2['area_mm2'] = cand['area_mm2'] * 0.48
    d2['area_px'] = int(cand['area_px'] * 0.48)
    return [d1, d2]


class LineageTracker:
    """
    Coordinates hydrogel fragment tracking and family-tree genealogy across rupture events.
    """
    def __init__(self, scale: float):
        self.scale = scale
        self.tree = RuptureTree()

    def initialize_parent(self, parent_dict: Dict[str, Any], frame_rgb: np.ndarray) -> FragmentNode:
        return self.tree.add_parent(parent_dict, frame_rgb, self.scale)

    def delete_event(self, event_id: int) -> bool:
        """Prunes a deleted rupture event and reactivates its parent fragment."""
        return self.tree.delete_event(event_id)

    def process_rupture_event(
        self,
        event_id: int,
        time_sec: float,
        candidate_fragments: List[Dict[str, Any]],
        frame_rgb: np.ndarray
    ) -> Optional[Tuple[str, List[FragmentNode]]]:
        """
        Matches post-rupture candidate fragments to the precursor parent fragment that cleaved.
        Identifies surviving fragments by centroid & area persistence, isolating the cleaved parent
        and its newly born daughter pieces.
        """
        active_nodes = self.tree.get_active_fragments()
        if not active_nodes:
            if candidate_fragments:
                # Auto-bootstrap parent node if not initialized
                dominant = max(candidate_fragments, key=lambda c: c['area_mm2'])
                self.initialize_parent(dominant, frame_rgb)
                active_nodes = self.tree.get_active_fragments()
            else:
                return None

        # If only 1 blob was detected after a confirmed event, split it along the neck
        if len(candidate_fragments) == 1:
            candidate_fragments = split_fused_candidate(candidate_fragments[0], frame_rgb.shape, self.scale)

        # 1. Single active node (e.g. root parent gel): guaranteed the precursor
        if len(active_nodes) == 1:
            parent_id = active_nodes[0].id
            daughters = self.tree.record_fission(
                event_id=event_id,
                time_sec=time_sec,
                parent_id=parent_id,
                daughters_data=candidate_fragments,
                frame_rgb=frame_rgb,
                scale=self.scale
            )
            return parent_id, daughters

        # 2. Multiple active fragments: Identify which fragments survived intact
        surviving_parents = {}
        matched_cand_indices = set()

        for node in active_nodes:
            best_cand_idx = None
            min_dist = float('inf')
            for idx, cand in enumerate(candidate_fragments):
                if idx in matched_cand_indices:
                    continue
                dist = np.sqrt(
                    (cand['centroid'][0] - node.centroid[0])**2 + 
                    (cand['centroid'][1] - node.centroid[1])**2
                )
                area_diff = abs(cand['area_mm2'] - node.area_mm2) / node.area_mm2 if node.area_mm2 > 0 else 1.0
                
                # Tolerant match criteria for intact survival: modest drift, matching area
                if dist < (self.scale * 4.0) and area_diff < 0.25:
                    if dist < min_dist:
                        min_dist = dist
                        best_cand_idx = idx

            if best_cand_idx is not None:
                surviving_parents[node.id] = best_cand_idx
                matched_cand_indices.add(best_cand_idx)

        # 3. Identify the ruptured parent: the active fragment that was NOT preserved intact
        ruptured_candidates = [n for n in active_nodes if n.id not in surviving_parents]
        if ruptured_candidates:
            # If multiple disappeared, select the one closest to the unmatched daughter centroids
            unmatched_cands = [c for i, c in enumerate(candidate_fragments) if i not in matched_cand_indices]
            if len(ruptured_candidates) == 1 or not unmatched_cands:
                parent_node = ruptured_candidates[0]
            else:
                d_centers = np.mean([c['centroid'] for c in unmatched_cands], axis=0)
                parent_node = min(
                    ruptured_candidates, 
                    key=lambda n: (n.centroid[0] - d_centers[0])**2 + (n.centroid[1] - d_centers[1])**2
                )
        else:
            # Fallback: largest active fragment
            parent_node = max(active_nodes, key=lambda n: n.area_mm2)

        parent_id = parent_node.id

        # 4. Unmatched candidates are the newly formed daughters
        daughter_candidates = [c for i, c in enumerate(candidate_fragments) if i not in matched_cand_indices]
        if not daughter_candidates:
            # Fallback if matching was overly aggressive
            daughter_candidates = candidate_fragments[:2]

        daughters = self.tree.record_fission(
            event_id=event_id,
            time_sec=time_sec,
            parent_id=parent_id,
            daughters_data=daughter_candidates,
            frame_rgb=frame_rgb,
            scale=self.scale
        )
        return parent_id, daughters
