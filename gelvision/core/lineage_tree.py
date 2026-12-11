from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import cv2
import pandas as pd
import plotly.graph_objects as go

def extract_thumbnail(
    image_rgb: np.ndarray, 
    contour: np.ndarray, 
    bbox: List[int], 
    padding: int = 30,
    outline_color: Tuple[int, int, int] = (253, 15, 253),
    thickness: int = 2
) -> np.ndarray:
    """
    Crops a tight region around the fragment with padding and draws an accurate boundary outline in vibrant pink.
    """
    x, y, w, h = bbox
    img_h, img_w = image_rgb.shape[:2]
    
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(img_w, x + w + padding)
    y2 = min(img_h, y + h + padding)
    
    crop = image_rgb[y1:y2, x1:x2].copy()
    
    # Shift contour coordinates to local crop frame
    shifted_cnt = contour.copy()
    shifted_cnt[:, :, 0] -= x1
    shifted_cnt[:, :, 1] -= y1
    
    cv2.drawContours(crop, [shifted_cnt], -1, outline_color, thickness)
    return crop


@dataclass
class FragmentNode:
    id: str
    generation: int
    parent_id: Optional[str]
    birth_time: float
    area_mm2: float
    area_px: int
    circularity: float
    centroid: Tuple[float, float]
    bbox: List[int]
    contour: np.ndarray
    death_time: Optional[float] = None
    children: List[str] = field(default_factory=list)
    is_active: bool = True
    rupture_event_id: Optional[int] = None
    thumbnail: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'fragment_id': self.id,
            'generation': self.generation,
            'parent_id': self.parent_id if self.parent_id else 'None (Root)',
            'status': 'Intact / Active' if self.is_active else f'Cleaved at {self.death_time:.1f}s',
            'birth_time_s': round(self.birth_time, 2),
            'death_time_s': round(self.death_time, 2) if self.death_time is not None else None,
            'area_mm2': round(self.area_mm2, 2),
            'area_px': int(self.area_px),
            'circularity': round(self.circularity, 3),
            'centroid_x': round(self.centroid[0], 1),
            'centroid_y': round(self.centroid[1], 1),
            'daughter_count': len(self.children),
            'children_ids': ", ".join(self.children) if self.children else "None"
        }


@dataclass
class RuptureEventRecord:
    event_id: int
    time_sec: float
    parent_id: str
    daughter_ids: List[str]
    parent_area_mm2: float
    daughter_areas_mm2: List[float]

    @property
    def total_daughter_area_mm2(self) -> float:
        return sum(self.daughter_areas_mm2)

    @property
    def mass_balance_pct(self) -> float:
        if self.parent_area_mm2 > 0:
            return (self.total_daughter_area_mm2 / self.parent_area_mm2) * 100.0
        return 100.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'event_id': self.event_id,
            'time_sec': round(self.time_sec, 2),
            'parent_id': self.parent_id,
            'daughter_ids': ", ".join(self.daughter_ids),
            'parent_area_mm2': round(self.parent_area_mm2, 2),
            'daughter_total_area_mm2': round(self.total_daughter_area_mm2, 2),
            'mass_balance_pct': round(self.mass_balance_pct, 1)
        }


class RuptureTree:
    """
    Genealogical tracking tree for hydrogel fragments undergoing decay-like rupture events.
    """
    def __init__(self):
        self.nodes: Dict[str, FragmentNode] = {}
        self.events: List[RuptureEventRecord] = []
        self.root_id: Optional[str] = None

    def add_parent(self, parent_dict: Dict[str, Any], frame_rgb: np.ndarray, scale: float) -> FragmentNode:
        root_id = "1"
        self.root_id = root_id
        
        thumbnail = extract_thumbnail(
            frame_rgb, 
            parent_dict['contour'], 
            parent_dict['bbox'], 
            outline_color=(253, 15, 253),
            thickness=3
        )
        
        node = FragmentNode(
            id=root_id,
            generation=0,
            parent_id=None,
            birth_time=float(parent_dict.get('birth_time', 0.0)),
            area_mm2=float(parent_dict['area_mm2']),
            area_px=int(parent_dict['area_px']),
            circularity=float(parent_dict['circularity']),
            centroid=parent_dict['centroid'],
            bbox=parent_dict['bbox'],
            contour=parent_dict['contour'],
            is_active=True,
            thumbnail=thumbnail
        )
        self.nodes[root_id] = node
        return node

    def record_fission(
        self,
        event_id: int,
        time_sec: float,
        parent_id: str,
        daughters_data: List[Dict[str, Any]],
        frame_rgb: np.ndarray,
        scale: float
    ) -> List[FragmentNode]:
        """
        Records a cleavage event where parent_id splits into 2 or more daughter fragments.
        """
        if parent_id not in self.nodes:
            raise ValueError(f"Parent fragment ID '{parent_id}' not found in RuptureTree.")

        parent_node = self.nodes[parent_id]
        parent_node.is_active = False
        parent_node.death_time = time_sec

        daughter_nodes = []
        daughter_ids = []
        daughter_areas = []

        gen = parent_node.generation + 1
        for idx, d_data in enumerate(daughters_data):
            d_id = f"{parent_id}.{idx + 1}"
            daughter_ids.append(d_id)
            daughter_areas.append(float(d_data['area_mm2']))

            thumb = extract_thumbnail(
                frame_rgb,
                d_data['contour'],
                d_data['bbox'],
                outline_color=(112, 48, 160) if gen == 1 else (253, 15, 253),
                thickness=2
            )

            d_node = FragmentNode(
                id=d_id,
                generation=gen,
                parent_id=parent_id,
                birth_time=time_sec,
                area_mm2=float(d_data['area_mm2']),
                area_px=int(d_data['area_px']),
                circularity=float(d_data['circularity']),
                centroid=d_data['centroid'],
                bbox=d_data['bbox'],
                contour=d_data['contour'],
                is_active=True,
                rupture_event_id=event_id,
                thumbnail=thumb
            )
            self.nodes[d_id] = d_node
            daughter_nodes.append(d_node)

        parent_node.children = daughter_ids

        event_record = RuptureEventRecord(
            event_id=event_id,
            time_sec=time_sec,
            parent_id=parent_id,
            daughter_ids=daughter_ids,
            parent_area_mm2=parent_node.area_mm2,
            daughter_areas_mm2=daughter_areas
        )
        self.events.append(event_record)
        return daughter_nodes

    def get_active_fragments(self) -> List[FragmentNode]:
        return [node for node in self.nodes.values() if node.is_active]

    def delete_event(self, event_id: int) -> bool:
        """
        Deletes a rupture event and prunes its descendants, restoring the parent fragment to active status.
        """
        ev_idx = None
        for i, ev in enumerate(self.events):
            if ev.event_id == event_id:
                ev_idx = i
                break
        if ev_idx is None:
            return False

        target_event = self.events[ev_idx]
        
        def get_all_descendants(nid: str) -> List[str]:
            desc = []
            if nid in self.nodes:
                for child_id in self.nodes[nid].children:
                    desc.append(child_id)
                    desc.extend(get_all_descendants(child_id))
            return desc

        nodes_to_remove = []
        for did in target_event.daughter_ids:
            nodes_to_remove.append(did)
            nodes_to_remove.extend(get_all_descendants(did))

        # Re-activate parent node
        if target_event.parent_id in self.nodes:
            p_node = self.nodes[target_event.parent_id]
            p_node.is_active = True
            p_node.death_time = None
            p_node.children = []

        # Remove daughter & descendant nodes
        for nid in set(nodes_to_remove):
            if nid in self.nodes:
                del self.nodes[nid]

        self.events.pop(ev_idx)
        return True

    def get_lineage_path(self, fragment_id: str) -> List[str]:
        """Returns the genealogical ancestral chain from root to this fragment."""
        path = []
        curr: Optional[str] = fragment_id
        while curr and curr in self.nodes:
            path.append(curr)
            curr = self.nodes[curr].parent_id
        return list(reversed(path))

    def to_dataframe(self) -> pd.DataFrame:
        columns = [
            'fragment_id', 'generation', 'parent_id', 'status',
            'birth_time_s', 'death_time_s', 'area_mm2', 'area_px',
            'circularity', 'centroid_x', 'centroid_y',
            'daughter_count', 'children_ids'
        ]
        if not self.nodes:
            return pd.DataFrame(columns=columns)
        rows = [node.to_dict() for node in self.nodes.values()]
        return pd.DataFrame(rows)

    def events_dataframe(self) -> pd.DataFrame:
        columns = [
            'event_id', 'time_sec', 'parent_id', 'daughter_ids',
            'parent_area_mm2', 'daughter_total_area_mm2', 'mass_balance_pct'
        ]
        if not self.events:
            return pd.DataFrame(columns=columns)
        rows = [ev.to_dict() for ev in self.events]
        return pd.DataFrame(rows)

    def build_dot_graph(self, highlighted_id: Optional[str] = None) -> str:
        """
        Generates Graphviz DOT string with lab-styled theme.
        Highlights the selected specimen with golden stroke and ring if specified.
        """
        lines = [
            "digraph RuptureLineage {",
            "  rankdir=LR;",
            "  bgcolor=\"transparent\";",
            "  node [fontname=\"Helvetica\", shape=box, style=\"filled,rounded\", penwidth=1.5];",
            "  edge [fontname=\"Helvetica\", color=\"#64748B\", penwidth=1.5, arrowsize=0.8];"
        ]

        if not self.nodes:
            lines.append('  "none" [label="No fragments tracked yet", fillcolor="#F1F5F9", color="#94A3B8"];')
            lines.append("}")
            return "\n".join(lines)

        for node in self.nodes.values():
            is_highlighted = (highlighted_id is not None and str(node.id) == str(highlighted_id))
            if is_highlighted:
                fill = "#FEF08A"
                border = "#D97706"
                fontcolor = "#92400E"
                penwidth = 3.5
            elif node.generation == 0:
                fill = "#FCE7F3"
                border = "#FD0FFD"
                fontcolor = "#831843"
                penwidth = 2.0
            elif node.is_active:
                fill = "#DCFCE7"
                border = "#22B14C"
                fontcolor = "#14532D"
                penwidth = 2.0
            else:
                fill = "#F3E8FF"
                border = "#7030A0"
                fontcolor = "#581C87"
                penwidth = 1.8

            if node.generation == 0:
                label_prefix = "Parent Gel"
            elif node.is_active:
                label_prefix = f"Intact Terminal (Gen {node.generation})"
            else:
                label_prefix = f"Cleaved Precursor (Gen {node.generation})"

            status_str = "Intact" if node.is_active else f"Cleaved at {node.death_time:.1f}s"
            node_label = f"#{node.id}: {label_prefix}\\nArea: {node.area_mm2:.1f} mm²\\nBorn: {node.birth_time:.1f}s\\n[{status_str}]"
            lines.append(f'  "{node.id}" [label="{node_label}", fillcolor="{fill}", color="{border}", fontcolor="{fontcolor}", penwidth={penwidth}];')

        for ev in self.events:
            for d_id in ev.daughter_ids:
                edge_label = f"Rupture #{ev.event_id}\\n({ev.time_sec:.1f}s)"
                lines.append(f'  "{ev.parent_id}" -> "{d_id}" [label="{edge_label}"];')

        lines.append("}")
        return "\n".join(lines)

    def build_plotly_mindmap(self, highlighted_id: Optional[str] = None) -> go.Figure:
        """
        Constructs an interactive 2D Plotly Tree/Mindmap figure with selectable nodes.
        X-axis = Generation / Time, Y-axis = Branch coordinate.
        Highlights the selected specimen if specified.
        """
        fig = go.Figure()

        if not self.nodes:
            fig.add_annotation(
                text="No hydrogel fragments tracked yet.<br>Confirm baseline parent gel and run analysis.",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=14, color="#64748B", family="Helvetica")
            )
            fig.update_layout(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                height=300
            )
            return fig

        if len(self.nodes) == 1:
            root = list(self.nodes.values())[0]
            is_hl = (highlighted_id is not None and str(root.id) == str(highlighted_id))
            root_color = "#FD0FFD"
            root_line_color = "#D97706" if is_hl else root_color
            root_fill = "rgba(254, 240, 138, 0.45)" if is_hl else "rgba(253, 15, 253, 0.18)"
            root_line_w = 4.0 if is_hl else 2.5

            # Compute relative scaled contour
            cnt = root.contour.squeeze()
            if cnt.ndim == 2 and len(cnt) > 2:
                cx, cy = root.centroid
                bx_w = max(1, root.bbox[2])
                bx_h = max(1, root.bbox[3])
                max_dim = max(bx_w, bx_h)
                scale_factor = 1.0 / max_dim
                poly_x = ((cnt[:, 0] - cx) * scale_factor).tolist()
                poly_y = (-(cnt[:, 1] - cy) * scale_factor).tolist()
                if poly_x[0] != poly_x[-1] or poly_y[0] != poly_y[-1]:
                    poly_x.append(poly_x[0])
                    poly_y.append(poly_y[0])

                # Specimen outline polygon
                fig.add_trace(go.Scatter(
                    x=poly_x,
                    y=poly_y,
                    mode='lines',
                    fill='toself',
                    fillcolor=root_fill,
                    line=dict(color=root_line_color, width=root_line_w),
                    hoverinfo='skip',
                    showlegend=False
                ))

            # Clickable anchor / label
            fig.add_trace(go.Scatter(
                x=[0],
                y=[0],
                mode='markers+text',
                text=[f"<b>#{root.id} (Parent Gel)</b><br>{root.area_mm2:.1f} mm²"],
                textposition='top center',
                textfont=dict(size=12, color='#0F172A', family='Helvetica'),
                marker=dict(
                    size=38 if is_hl else 30,
                    color="rgba(0,0,0,0)",
                    line=dict(color=root_line_color, width=2.0)
                ),
                customdata=[root.id],
                hovertext=[
                    f"<b>Parent Hydrogel #{root.id}</b><br>"
                    f"Area: {root.area_mm2:.1f} mm² ({root.area_px:,} px)<br>"
                    f"Circularity: {root.circularity:.3f}<br>"
                    f"Status: Intact Specimen Baseline<br>"
                    f"<i>Click piece to inspect isolated specimen</i>"
                ],
                hovertemplate="%{hovertext}<extra></extra>",
                name="Parent Gel"
            ))
            fig.update_layout(
                title=dict(
                    text="Hydrogel Rupture Lineage Mindmap (Specimen #1 Baseline)",
                    font=dict(size=15, color="#0F172A")
                ),
                xaxis=dict(
                    title="Lineage Generation",
                    range=[-1, 1],
                    tickvals=[0],
                    ticktext=["Gen 0 (Parent Gel)"],
                    showgrid=True,
                    gridcolor="#F1F5F9"
                ),
                yaxis=dict(visible=False, range=[-1, 1]),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                hovermode="closest",
                clickmode="event+select",
                margin=dict(l=40, r=40, t=50, b=40),
                height=320
            )
            return fig

        # Hierarchical tree coordinates
        # Assign depth (generation) as X, and vertical position within generation as Y
        gen_buckets: Dict[int, List[str]] = {}
        for nid, node in self.nodes.items():
            gen_buckets.setdefault(node.generation, []).append(nid)

        coords: Dict[str, Tuple[float, float]] = {}
        max_gen = max(gen_buckets.keys()) if gen_buckets else 0

        # Spread nodes with generous horizontal and vertical separation
        max_count_in_gen = max(len(nids) for nids in gen_buckets.values()) if gen_buckets else 1
        v_spacing = 3.6
        for gen, nids in gen_buckets.items():
            count = len(nids)
            total_span = (count - 1) * v_spacing
            start_y = -total_span / 2.0
            for idx, nid in enumerate(nids):
                # Generous horizontal spacing per generation
                coords[nid] = (float(gen) * 2.8, start_y + idx * v_spacing)

        # Determine global scale across all fragments to preserve true relative area/proportions
        max_box_dim = 1.0
        for node in self.nodes.values():
            if node.bbox and len(node.bbox) == 4:
                bw, bh = max(1, node.bbox[2]), max(1, node.bbox[3])
                if max(bw, bh) > max_box_dim:
                    max_box_dim = float(max(bw, bh))

        # Outline visual span in data units (approx 1.8 units wide for the largest parent piece)
        coord_scale = 1.8 / max_box_dim

        # Draw connecting branch edges
        edge_x = []
        edge_y = []
        for ev in self.events:
            px, py = coords[ev.parent_id]
            for did in ev.daughter_ids:
                if did in coords:
                    dx, dy = coords[did]
                    # Orthogonal elbow line
                    mid_x = (px + dx) / 2.0
                    edge_x.extend([px, mid_x, mid_x, dx, None])
                    edge_y.extend([py, py, dy, dy, None])

        fig.add_trace(go.Scatter(
            x=edge_x,
            y=edge_y,
            mode='lines',
            line=dict(color='#CBD5E1', width=2),
            hoverinfo='none',
            showlegend=False
        ))

        # Render piece outlines (true relative scale) and interactive markers
        node_x = []
        node_y = []
        node_ids = []
        node_texts = []
        node_sizes = []
        node_line_colors = []
        node_line_widths = []
        hover_texts = []

        for nid, node in self.nodes.items():
            cx, cy = coords[nid]
            node_x.append(cx)
            node_y.append(cy)
            node_ids.append(nid)

            is_hl = (highlighted_id is not None and str(nid) == str(highlighted_id))

            # Unified Color scheme:
            # - Parent: Lab UV Pink (#FD0FFD)
            # - Terminal (Intact): Polymer Green (#22B14C)
            # - Cleaved (Precursor): Violet (#7030A0)
            if node.generation == 0:
                stroke_color = "#FD0FFD"
                fill_color = "rgba(253, 15, 253, 0.18)"
            elif node.is_active:
                stroke_color = "#22B14C"
                fill_color = "rgba(34, 177, 76, 0.18)"
            else:
                stroke_color = "#7030A0"
                fill_color = "rgba(112, 48, 160, 0.18)"

            if is_hl:
                outline_stroke = "#D97706"  # Amber highlight
                outline_fill = "rgba(254, 240, 138, 0.45)"
                outline_width = 3.8
            else:
                outline_stroke = stroke_color
                outline_fill = fill_color
                outline_width = 2.2

            # Render fragment shape outline if contour available
            if node.contour is not None:
                cnt = node.contour.squeeze()
                if cnt.ndim == 2 and len(cnt) > 2:
                    cent_x, cent_y = node.centroid
                    poly_x = (cx + (cnt[:, 0] - cent_x) * coord_scale).tolist()
                    poly_y = (cy - (cnt[:, 1] - cent_y) * coord_scale).tolist()
                    if poly_x[0] != poly_x[-1] or poly_y[0] != poly_y[-1]:
                        poly_x.append(poly_x[0])
                        poly_y.append(poly_y[0])

                    # Highlight halo aura behind selected node outline
                    if is_hl:
                        fig.add_trace(go.Scatter(
                            x=poly_x,
                            y=poly_y,
                            mode='lines',
                            line=dict(color='rgba(245, 158, 11, 0.35)', width=outline_width + 8.0),
                            hoverinfo='none',
                            showlegend=False
                        ))

                    fig.add_trace(go.Scatter(
                        x=poly_x,
                        y=poly_y,
                        mode='lines',
                        fill='toself',
                        fillcolor=outline_fill,
                        line=dict(color=outline_stroke, width=outline_width),
                        hoverinfo='skip',
                        showlegend=False
                    ))

            # Display text
            node_texts.append(f"<b>#{nid}</b><br>{node.area_mm2:.1f} mm²")

            # Click target size scaled with relative piece area
            target_size = max(26.0, min(56.0, 18.0 + np.sqrt(node.area_mm2) * 2.2))
            if is_hl:
                target_size += 6.0
                node_line_colors.append("#D97706")
                node_line_widths.append(3.0)
            else:
                node_line_colors.append(stroke_color)
                node_line_widths.append(1.5)
            node_sizes.append(target_size)

            # Hover breakdown
            state_label = "Intact (Terminal Fragment)" if node.is_active else f"Cleaved at {node.death_time:.1f} s"
            hover = (
                f"<b>Hydrogel Fragment #{nid}</b><br>"
                f"Generation: {node.generation}<br>"
                f"Status: {state_label}<br>"
                f"Area: {node.area_mm2:.1f} mm² ({node.area_px:,} px)<br>"
                f"Circularity: {node.circularity:.3f}<br>"
                f"Born at: {node.birth_time:.1f} s<br>"
                f"Daughter pieces: {len(node.children)}<br>"
                f"<i>Click piece to inspect isolated specimen</i>"
            )
            hover_texts.append(hover)

        # Clickable anchor nodes with annotations
        fig.add_trace(go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers+text',
            text=node_texts,
            textposition='top center',
            textfont=dict(size=12, color='#0F172A', family='Helvetica'),
            marker=dict(
                size=node_sizes,
                color="rgba(0,0,0,0)",  # Transparent fill reveals fragment outline shape
                line=dict(color=node_line_colors, width=node_line_widths),
                opacity=0.95
            ),
            customdata=node_ids,
            hovertemplate="%{hovertext}<extra></extra>",
            hovertext=hover_texts,
            showlegend=False
        ))

        # Dynamic calculated height based on tree spread
        calc_height = max(420, 180 + max_count_in_gen * 110)

        # Y-range calculation to guarantee no node label clipping
        all_y = [c[1] for c in coords.values()]
        min_y = min(all_y) - 2.5
        max_y = max(all_y) + 3.0

        fig.update_layout(
            title=dict(
                text="Hydrogel Rupture Lineage Mindmap",
                font=dict(size=16, color="#0F172A"),
                x=0.01, y=0.98
            ),
            xaxis=dict(
                title=dict(text="Lineage Generation", font=dict(size=13, color="#475569")),
                tickmode='array',
                tickvals=[float(g) * 2.8 for g in range(max_gen + 1)],
                ticktext=[f"Gen {g} ({'Parent' if g==0 else 'Gen ' + str(g)})" for g in range(max_gen + 1)],
                showgrid=True,
                gridcolor="#F1F5F9",
                zeroline=False,
                range=[-1.2, float(max_gen) * 2.8 + 1.2]
            ),
            yaxis=dict(
                showticklabels=False,
                showgrid=False,
                zeroline=False,
                range=[min_y, max_y]
            ),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            hovermode="closest",
            clickmode="event+select",
            margin=dict(l=30, r=30, t=55, b=45),
            height=calc_height
        )
        return fig
