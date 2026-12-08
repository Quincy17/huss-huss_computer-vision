"""Unified Elastic 3D Curved Gradient Surface <-> Highlighted Purple 3D Sphere renderer."""

from __future__ import annotations

import math

import cv2
import numpy as np

import config
from src.gesture_3d import Holo3DState, smoothstep


class Holo3DRenderer:
    """Renders seamless morphing between an elastic 3D curved gradient surface and a purple 3D sphere."""

    def __init__(self, n_subdiv: int = config.MESH_SUBDIVISIONS) -> None:
        self.n_subdiv = n_subdiv
        self._build_unified_mesh(n_subdiv)
        self._build_uv_sphere_overlay()
        self._build_elastic_rect_mesh(config.RECT_GRID_U, config.RECT_GRID_V)

    def _build_unified_mesh(self, n: int) -> None:
        grid = np.linspace(-1.0, 1.0, n + 1, dtype=np.float32)
        verts: list[list[float]] = []
        polylines: list[np.ndarray] = []

        face_defs = [
            (0, -1.0, 1, 2),
            (0, +1.0, 1, 2),
            (1, -1.0, 0, 2),
            (1, +1.0, 0, 2),
            (2, -1.0, 0, 1),
            (2, +1.0, 0, 1),
        ]

        stride = n + 1
        for axis_f, val_f, axis_u, axis_v in face_defs:
            base_idx = len(verts)
            for i in range(stride):
                for j in range(stride):
                    pt = [0.0, 0.0, 0.0]
                    pt[axis_f] = val_f
                    pt[axis_u] = float(grid[i])
                    pt[axis_v] = float(grid[j])
                    verts.append(pt)

            for i in range(stride):
                row_idx = [base_idx + i * stride + j for j in range(stride)]
                col_idx = [base_idx + j * stride + i for j in range(stride)]
                polylines.append(np.array(row_idx, dtype=np.int32))
                polylines.append(np.array(col_idx, dtype=np.int32))

        cube_v = np.array(verts, dtype=np.float32)
        self.cube_verts = cube_v
        self.polylines = polylines

        # Analytical Spherified Cube mapping -> uniform spherical wireframe
        x, y, z = cube_v[:, 0], cube_v[:, 1], cube_v[:, 2]
        x2, y2, z2 = x * x, y * y, z * z
        xs = x * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * y2 - 0.5 * z2 + (y2 * z2) / 3.0))
        ys = y * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * z2 - 0.5 * x2 + (z2 * x2) / 3.0))
        zs = z * np.sqrt(np.maximum(0.0, 1.0 - 0.5 * x2 - 0.5 * y2 + (x2 * y2) / 3.0))
        self.sphere_verts = np.stack([xs, ys, zs], axis=1).astype(np.float32)

    def _build_uv_sphere_overlay(self) -> None:
        rings: list[np.ndarray] = []
        segs = 36
        thetas = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False, dtype=np.float32)

        for lat in np.linspace(-math.pi * 0.42, math.pi * 0.42, 7, dtype=np.float32):
            r = math.cos(float(lat))
            y = math.sin(float(lat))
            pts = np.stack(
                [r * np.cos(thetas), np.full_like(thetas, y), r * np.sin(thetas)],
                axis=1,
            )
            rings.append(pts.astype(np.float32))

        for lon in np.linspace(0.0, math.pi, 8, endpoint=False, dtype=np.float32):
            c_lon, s_lon = math.cos(float(lon)), math.sin(float(lon))
            x = np.cos(thetas) * c_lon
            y = np.sin(thetas)
            z = np.cos(thetas) * s_lon
            rings.append(np.stack([x, y, z], axis=1).astype(np.float32))

        self.uv_rings = rings

    def _build_elastic_rect_mesh(self, n_u: int, n_v: int) -> None:
        """Precompute curved 3D elastic surface mesh (13x7 vertices, 72 shaded gradient quads)."""
        us = np.linspace(-1.0, 1.0, n_u + 1, dtype=np.float32)
        vs = np.linspace(-1.0, 1.0, n_v + 1, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)  # shape (n_v + 1, n_u + 1)

        self._rect_u = uu.reshape(-1)
        self._rect_v = vv.reshape(-1)
        self._rect_nu = n_u
        self._rect_nv = n_v

        stride = n_u + 1
        quads: list[list[int]] = []
        quad_colors: list[tuple[int, int, int]] = []
        for r in range(n_v):
            for c in range(n_u):
                i0 = r * stride + c
                i1 = i0 + 1
                i2 = i1 + stride
                i3 = i0 + stride
                quads.append([i0, i1, i2, i3])
                u_center = 0.5 * (float(us[c]) + float(us[c + 1]))
                quad_colors.append(self._grad_color_at(0.5 * (u_center + 1.0)))

        self._rect_quads = np.array(quads, dtype=np.int32)
        self._rect_quad_colors = np.array(quad_colors, dtype=np.float32)

        self._rect_rows = [
            np.array([r * stride + c for c in range(stride)], dtype=np.int32)
            for r in range(n_v + 1)
        ]
        self._rect_cols = [
            np.array([r * stride + c for r in range(n_v + 1)], dtype=np.int32)
            for c in range(stride)
        ]

    @staticmethod
    def _grad_color_at(t: float) -> tuple[int, int, int]:
        t = float(np.clip(t, 0.0, 1.0))
        c0 = np.array(config.RECT_GRAD_LEFT_BGR, dtype=np.float32)
        c1 = np.array(config.RECT_GRAD_MID_BGR, dtype=np.float32)
        c2 = np.array(config.RECT_GRAD_RIGHT_BGR, dtype=np.float32)
        if t <= 0.5:
            u = t * 2.0
            col = (1.0 - u) * c0 + u * c1
        else:
            u = (t - 0.5) * 2.0
            col = (1.0 - u) * c1 + u * c2
        return tuple(int(round(v)) for v in col)

    @staticmethod
    def _deform_elastic_surface(
        u: np.ndarray,
        v: np.ndarray,
        state: Holo3DState,
        vis_scale: float,
    ) -> np.ndarray:
        """Compute 3D curved, arched, waist-pinched, and wrist-twisted vertices (edges u=+/-1 locked)."""
        bell = np.maximum(0.0, 1.0 - u * u)
        hx = float(state.half_extents[0]) * vis_scale
        hy = float(state.half_extents[1]) * vis_scale

        lag = state.elastic_lag_local
        x = u * hx + float(lag[0]) * 0.45 * bell
        y = v * hy * (1.0 - state.elastic_waist * bell) + float(lag[1]) * 0.85 * bell
        z = (
            state.elastic_arch_z * vis_scale * bell * (1.0 - 0.16 * v * v)
            + state.elastic_wave_amp
            * vis_scale
            * bell
            * np.sin(u * math.pi * 1.5 + state.elastic_wave_phase)
            + float(lag[2]) * 0.65 * bell
        )

        # Smooth 3D torsion twist from left palm (u=-1) to right palm (u=+1)
        t_u = 0.5 * (u + 1.0)
        twist_l, twist_r = state.elastic_twist_lr
        phi = (1.0 - t_u) * twist_l + t_u * twist_r
        c_p = np.cos(phi)
        s_p = np.sin(phi)
        y_rot = y * c_p - z * s_p
        z_rot = y * s_p + z * c_p
        return np.stack([x, y_rot, z_rot], axis=1).astype(np.float32)

    @staticmethod
    def _project_points(pts_3d: np.ndarray, fw: int, fh: int) -> tuple[np.ndarray, np.ndarray]:
        focal = config.FOV_FOCAL_FACTOR * max(fw, fh)
        z_eff = np.maximum(pts_3d[:, 2] + config.CAMERA_Z_OFFSET, 60.0)
        u = focal * (pts_3d[:, 0] / z_eff) + fw * 0.5
        v = focal * (pts_3d[:, 1] / z_eff) + fh * 0.5
        return np.stack([u, v], axis=1), pts_3d[:, 2]

    @staticmethod
    def _render_charging_cue(frame: np.ndarray, state: Holo3DState) -> np.ndarray:
        if state.left_anchor_px is None or state.right_anchor_px is None:
            return frame
        mid = 0.5 * (state.left_anchor_px + state.right_anchor_px)
        cx, cy = int(round(mid[0])), int(round(mid[1]))
        radius = int(14 + 18 * state.charge_progress)
        glow = np.zeros_like(frame)
        cv2.circle(glow, (cx, cy), radius, config.RECT_GRAD_LEFT_BGR, 3, cv2.LINE_AA)
        cv2.circle(glow, (cx, cy), max(4, radius // 3), (255, 255, 255), -1, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=6.0)
        out = cv2.addWeighted(frame, 1.0, glow, 0.9, 0)
        cv2.circle(out, (cx, cy), radius, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    def _draw_elastic_gradient_surface(
        self,
        frame: np.ndarray,
        glow_half: np.ndarray,
        core_layer: np.ndarray,
        state: Holo3DState,
        rect_weight: float,
        vis_scale: float,
    ) -> np.ndarray:
        fh, fw = frame.shape[:2]
        e = state.morph_eased
        p_elastic = self._deform_elastic_surface(self._rect_u, self._rect_v, state, vis_scale)

        if e > 0.02:
            # Curve the surface gently inward toward the sphere patch during morph
            theta_u = self._rect_u * (math.pi * 0.45)
            phi_v = self._rect_v * (math.pi * 0.35)
            sr = state.sphere_radius * vis_scale
            p_patch = np.stack(
                [
                    sr * np.sin(theta_u) * np.cos(phi_v),
                    sr * np.sin(phi_v),
                    -sr * np.cos(theta_u) * np.cos(phi_v),
                ],
                axis=1,
            ).astype(np.float32)
            p_local = (1.0 - e) * p_elastic + e * p_patch
        else:
            p_local = p_elastic

        p_world = p_local @ state.rotation_mat.T + state.center_3d
        pts_2d, _ = self._project_points(p_world, fw, fh)
        pts_int = np.round(pts_2d).astype(np.int32)

        # Vectorized 3D directional + specular shading across all 72 quads
        q_w = p_world[self._rect_quads]  # (72, 4, 3)
        normals = np.cross(q_w[:, 1] - q_w[:, 0], q_w[:, 3] - q_w[:, 0])
        n_len = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
        normals /= n_len
        # Flip normals pointing away from camera so twisted ribbon backs stay shaded
        flip_mask = (normals[:, 2] > 0.0)[:, None]
        normals = np.where(flip_mask, -normals, normals)

        light_dir = np.array([-0.28, -0.45, -0.85], dtype=np.float32)
        light_dir /= float(np.linalg.norm(light_dir))
        view_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        half_vec = light_dir + view_dir
        half_vec /= float(np.linalg.norm(half_vec))

        diff = np.clip(np.sum(normals * light_dir, axis=1), 0.0, 1.0)[:, None]
        spec = (np.clip(np.sum(normals * half_vec, axis=1), 0.0, 1.0) ** 8)[:, None]
        lit_bgr = np.clip(
            self._rect_quad_colors * (0.60 + 0.54 * diff) + 255.0 * (0.50 * spec),
            0.0,
            255.0,
        ).astype(np.uint8)

        # Painter's algorithm back-to-front fill on tight ROI
        x1 = max(0, int(np.min(pts_int[:, 0])) - 2)
        y1 = max(0, int(np.min(pts_int[:, 1])) - 2)
        x2 = min(fw, int(np.max(pts_int[:, 0])) + 3)
        y2 = min(fh, int(np.max(pts_int[:, 1])) + 3)

        if x2 > x1 and y2 > y1:
            roi_w = x2 - x1
            roi_h = y2 - y1
            roi_fill = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            roi_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)

            offset = np.array([x1, y1], dtype=np.int32)
            mean_z = np.mean(q_w[:, :, 2], axis=1)
            order = np.argsort(-mean_z)
            for q_idx in order:
                poly = pts_int[self._rect_quads[q_idx]] - offset
                col = (int(lit_bgr[q_idx, 0]), int(lit_bgr[q_idx, 1]), int(lit_bgr[q_idx, 2]))
                cv2.fillConvexPoly(roi_fill, poly, col)
                cv2.fillConvexPoly(roi_mask, poly, 255)

            alpha_map = (roi_mask.astype(np.float32) / 255.0)[:, :, None] * (
                0.48 * rect_weight * state.visibility
            )
            roi = frame[y1:y2, x1:x2].astype(np.float32)
            blended = roi * (1.0 - alpha_map) + roi_fill.astype(np.float32) * alpha_map
            frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

        # Interior curved wireframe ribs (make 3D bending & twist immediately visible)
        rib_glow_polys: list[np.ndarray] = []
        rib_core_polys: list[np.ndarray] = []
        for r_idx in range(1, self._rect_nv):
            poly = pts_int[self._rect_rows[r_idx]]
            rib_core_polys.append(poly)
            rib_glow_polys.append(poly // 2)
        for c_idx in range(1, self._rect_nu):
            poly = pts_int[self._rect_cols[c_idx]]
            rib_core_polys.append(poly)
            rib_glow_polys.append(poly // 2)

        rib_glow_col = tuple(int(v * 0.45 * rect_weight) for v in config.COLOR_CUBE_BGR)
        rib_core_col = tuple(int(v * 0.55 * rect_weight) for v in (235, 245, 255))
        if rib_glow_polys:
            cv2.polylines(glow_half, rib_glow_polys, False, rib_glow_col, 1, cv2.LINE_AA)
            cv2.polylines(core_layer, rib_core_polys, False, rib_core_col, 1, cv2.LINE_AA)

        # Multi-stop glowing curved top & bottom gradient borders
        top_row = pts_int[self._rect_rows[0]]
        bot_row = pts_int[self._rect_rows[-1]]
        for idx in range(self._rect_nu):
            t_seg = (idx + 0.5) / self._rect_nu
            col = self._grad_color_at(t_seg)
            glow_col = tuple(int(v * rect_weight) for v in col)
            core_col = tuple(int((0.65 * v + 90.0) * rect_weight) for v in col)
            for row_pts in (top_row, bot_row):
                pa = (int(row_pts[idx, 0]), int(row_pts[idx, 1]))
                pb = (int(row_pts[idx + 1, 0]), int(row_pts[idx + 1, 1]))
                cv2.line(glow_half, (pa[0] // 2, pa[1] // 2), (pb[0] // 2, pb[1] // 2), glow_col, 3, cv2.LINE_AA)
                cv2.line(core_layer, pa, pb, core_col, 2, cv2.LINE_AA)

        # Palm-glued Left & Right curved side edges + glowing palm anchor nodes
        left_col_pts = pts_int[self._rect_cols[0]]
        right_col_pts = pts_int[self._rect_cols[-1]]
        left_col = tuple(int(v * rect_weight) for v in config.RECT_GRAD_LEFT_BGR)
        right_col = tuple(int(v * rect_weight) for v in config.RECT_GRAD_RIGHT_BGR)
        white_col = tuple(int(255 * rect_weight) for _ in range(3))

        cv2.polylines(glow_half, [left_col_pts // 2], False, left_col, 4, cv2.LINE_AA)
        cv2.polylines(core_layer, [left_col_pts], False, white_col, 2, cv2.LINE_AA)

        cv2.polylines(glow_half, [right_col_pts // 2], False, right_col, 4, cv2.LINE_AA)
        cv2.polylines(core_layer, [right_col_pts], False, white_col, 2, cv2.LINE_AA)

        mid_r = self._rect_nv // 2
        for pt, col in ((left_col_pts[mid_r], left_col), (right_col_pts[mid_r], right_col)):
            ix, iy = int(pt[0]), int(pt[1])
            cv2.circle(glow_half, (ix // 2, iy // 2), 7, col, -1, cv2.LINE_AA)
            cv2.circle(core_layer, (ix, iy), 8, col, 2, cv2.LINE_AA)
            cv2.circle(core_layer, (ix, iy), 4, white_col, -1, cv2.LINE_AA)

        return frame

    def render(self, frame: np.ndarray, state: Holo3DState) -> np.ndarray:
        if state.is_charging and not state.visible:
            return self._render_charging_cue(frame, state)

        if not state.visible or state.visibility <= 0.01:
            return frame

        fh, fw = frame.shape[:2]
        e = state.morph_eased
        vis_scale = 0.25 + 0.75 * smoothstep(state.visibility)

        glow_half = np.zeros((max(1, fh // 2), max(1, fw // 2), 3), dtype=np.uint8)
        core_layer = np.zeros_like(frame)

        # 1. Elastic 3D Curved Gradient Surface (fades smoothly as e: 0 -> 1)
        rect_weight = max(0.0, 1.0 - e)
        if rect_weight > 0.02:
            frame = self._draw_elastic_gradient_surface(
                frame, glow_half, core_layer, state, rect_weight, vis_scale
            )

        # 2. Unified Morphing Wireframe (Elastic Surface -> Highlighted Purple 3D Sphere)
        morph_wire_alpha = smoothstep(e / 0.35)
        if morph_wire_alpha > 0.02:
            p_cube = self._deform_elastic_surface(
                self.cube_verts[:, 0], self.cube_verts[:, 1], state, vis_scale
            )
            p_sphere = self.sphere_verts * (state.sphere_radius * vis_scale)
            p_local = (1.0 - e) * p_cube + e * p_sphere

            p_world = p_local @ state.rotation_mat.T + state.center_3d
            pts_2d, z_vals = self._project_points(p_world, fw, fh)
            pts_int = np.round(pts_2d).astype(np.int32)

            if len(pts_int) >= 3:
                hull = cv2.convexHull(pts_int)
                fill_alpha = 0.20 * e * state.visibility
                if fill_alpha > 0.01:
                    x, y, bw, bh = cv2.boundingRect(hull)
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(fw, x + bw), min(fh, y + bh)
                    if x2 > x1 and y2 > y1:
                        roi = frame[y1:y2, x1:x2]
                        fill_roi = roi.copy()
                        cv2.fillConvexPoly(
                            fill_roi, hull - np.array([x1, y1]), config.COLOR_SPHERE_BGR
                        )
                        frame[y1:y2, x1:x2] = cv2.addWeighted(
                            roi, 1.0 - fill_alpha, fill_roi, fill_alpha, 0
                        )

            base_col = np.array(state.color_bgr, dtype=np.float32) * morph_wire_alpha
            front_col = tuple(int(c) for c in np.clip(base_col, 0, 255))
            back_col = tuple(int(c) for c in np.clip(base_col * 0.34, 0, 255))
            core_front = tuple(
                int(c) for c in np.clip(base_col * 0.75 + 65.0 * morph_wire_alpha, 0, 255)
            )
            core_back = tuple(int(c) for c in np.clip(base_col * 0.40, 0, 255))

            z_mid = float(state.center_3d[2])
            back_polys_half: list[np.ndarray] = []
            front_polys_half: list[np.ndarray] = []
            back_polys_full: list[np.ndarray] = []
            front_polys_full: list[np.ndarray] = []

            for idx_arr in self.polylines:
                poly_full = pts_int[idx_arr]
                poly_half = poly_full // 2
                if float(np.mean(z_vals[idx_arr])) < z_mid:
                    front_polys_full.append(poly_full)
                    front_polys_half.append(poly_half)
                else:
                    back_polys_full.append(poly_full)
                    back_polys_half.append(poly_half)

            if back_polys_half:
                cv2.polylines(glow_half, back_polys_half, False, back_col, 1, cv2.LINE_AA)
                cv2.polylines(core_layer, back_polys_full, False, core_back, 1, cv2.LINE_AA)
            if front_polys_half:
                cv2.polylines(glow_half, front_polys_half, False, front_col, 2, cv2.LINE_AA)
                cv2.polylines(core_layer, front_polys_full, False, core_front, 1, cv2.LINE_AA)

        # 3. Highlighted Purple 3D Sphere UV rings + luminous lavender-white specular highlight
        if e > 0.08:
            uv_col_glow = tuple(int(v * e) for v in config.COLOR_SPHERE_BGR)
            uv_col_core = tuple(int(v * e) for v in config.COLOR_SPHERE_HIGHLIGHT_BGR)
            uv_half: list[np.ndarray] = []
            uv_full: list[np.ndarray] = []
            for ring in self.uv_rings:
                r_world = (
                    (ring * (state.sphere_radius * vis_scale)) @ state.rotation_mat.T
                    + state.center_3d
                )
                r_2d, _ = self._project_points(r_world, fw, fh)
                r_int = np.round(r_2d).astype(np.int32)
                uv_full.append(r_int)
                uv_half.append(r_int // 2)
            cv2.polylines(glow_half, uv_half, True, uv_col_glow, 2, cv2.LINE_AA)
            cv2.polylines(core_layer, uv_full, True, uv_col_core, 1, cv2.LINE_AA)

            c2d, _ = self._project_points(state.center_3d[None, :], fw, fh)
            edge_2d, _ = self._project_points(
                (
                    state.center_3d
                    + np.array([state.sphere_radius * vis_scale, 0.0, 0.0], dtype=np.float32)
                )[None, :],
                fw,
                fh,
            )
            r_px = max(8.0, float(np.linalg.norm(edge_2d[0] - c2d[0])))
            hx = int(round((c2d[0, 0] - 0.30 * r_px) * 0.5))
            hy = int(round((c2d[0, 1] - 0.30 * r_px) * 0.5))
            hr = max(4, int(round(0.24 * r_px)))
            hl_col = tuple(int(v * e) for v in config.COLOR_SPHERE_HIGHLIGHT_BGR)
            cv2.circle(glow_half, (hx, hy), hr, hl_col, -1, cv2.LINE_AA)
            cv2.circle(
                glow_half,
                (int(round(c2d[0, 0] * 0.5)), int(round(c2d[0, 1] * 0.5))),
                max(5, int(round(r_px * 0.5))),
                hl_col,
                2,
                cv2.LINE_AA,
            )

        # Apply Gaussian bloom and composite onto frame
        bloom_half = cv2.GaussianBlur(glow_half, (0, 0), sigmaX=config.BLOOM_SIGMA)
        bloom_full = cv2.resize(bloom_half, (fw, fh), interpolation=cv2.INTER_LINEAR)

        vis_alpha = float(np.clip(state.visibility, 0.0, 1.0))
        out = cv2.addWeighted(frame, 1.0, bloom_full, config.BLOOM_STRENGTH * vis_alpha, 0)
        out = cv2.addWeighted(out, 1.0, core_layer, 0.90 * vis_alpha, 0)
        return out
