"""S0 应急感知原型（grok 主笔超时时的备用基线与交叉校验）。

仅依赖本地截图与 OpenCV/numpy，不截屏、不操作输入。
适用范围：颜色较均匀的方块；特殊纹理方块可能低置信返回 None。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

import score_ocr

_CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
if str(_CONTRACTS) not in sys.path:
    sys.path.insert(0, str(_CONTRACTS))
from jump_contracts import (  # noqa: E402
    GamePhase,
    PerceptionResult,
    PieceDetection,
    Point,
    Rect,
    TargetDetection,
)

# 全流程统一参考坐标系：无论如何缩放游戏窗口，视觉、U-BAC 按压模型和顶面偏移
# 都在这个坐标系中计算；鼠标点击坐标仍由真实窗口几何得到。
REFERENCE_SIZE = (662, 1245)


def normalize_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """把窗口截图映射到标准 662×1245 坐标系；已是标准尺寸则原样返回。"""
    h, w = frame_bgr.shape[:2]
    if (w, h) == REFERENCE_SIZE:
        return frame_bgr
    shrinking = w > REFERENCE_SIZE[0] or h > REFERENCE_SIZE[1]
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return cv2.resize(frame_bgr, REFERENCE_SIZE, interpolation=interp)


def _piece_mask(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = ((h > 100) & (h < 170) & (s > 35) & (v > 30) & (v < 140)).astype(np.uint8) * 255
    mask[: max(80, frame_bgr.shape[0] // 15), :] = 0
    return mask


def locate_piece(frame_bgr: np.ndarray) -> PieceDetection | None:
    # 普通深蓝紫棋子
    mask = _piece_mask(frame_bgr)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if 1200 <= area <= 9000 and 20 <= w <= 90 and 45 <= h <= 160 and h / max(w, 1) >= 1.1:
            score = area + y * 0.5
            if best is None or score > best[0]:
                best = (score, i, (x, y, w, h, area))
    method = "hsv_bluepurple_body"
    if best is None:
        # 新一局/换装可能是银白色棋子：低饱和中高亮、细长竖形，位于方块顶面附近
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        _, s, v = cv2.split(hsv)
        # 银白棋子是近乎中性灰（B/G/R 通道差很小）；背景/阴影通常带暖色或蓝色调，用通道差排除
        b_, g_, r_ = cv2.split(frame_bgr)
        b_, g_, r_ = b_.astype(np.int16), g_.astype(np.int16), r_.astype(np.int16)
        neutral = (np.maximum(np.maximum(b_, g_), r_) - np.minimum(np.minimum(b_, g_), r_)) <= 12
        # 以每行左右边缘中位亮度作为背景参考，排除同样低饱和但接近背景亮度的区域
        row_bg = np.median(np.concatenate([v[:, :12], v[:, -12:]], axis=1).astype(np.float32), axis=1)[:, None]
        darker_than_bg = v.astype(np.float32) < (row_bg - 15.0)
        silver = (neutral & (v > 120) & (v < 220) & darker_than_bg).astype(np.uint8) * 255
        silver[: max(120, frame_bgr.shape[0] // 10), :] = 0
        n2, labels2, stats2, cents2 = cv2.connectedComponentsWithStats(silver, 8)
        heads = []
        bodies = []
        for i in range(1, n2):
            x, y, w, h, area = (int(q) for q in stats2[i])
            if 600 <= area <= 1800 and 26 <= w <= 50 and 24 <= h <= 50:
                aspect = w / max(h, 1)
                if 0.68 <= aspect <= 1.45 and y > 0.35 * frame_bgr.shape[0]:
                    heads.append((i, (x, y, w, h, area), (float(cents2[i][0]), float(cents2[i][1]))))
            if 1200 <= area <= 9000 and 24 <= w <= 84 and 45 <= h <= 160 and h / max(w, 1) >= 1.15:
                bodies.append((i, (x, y, w, h, area), (float(cents2[i][0]), float(cents2[i][1]))))

        def body_has_silver_head(body_item) -> bool:
            _, (bx, by, bw, bh, _), (bcx, _) = body_item
            for _, (hx, hy, hw, hh, _), (hcx, hcy) in heads:
                # 头在身体正上方且间距很小（同一银白棋子的头身组合）
                if abs(hcx - bcx) <= max(10.0, 0.30 * bw) and -2.0 <= by - (hy + hh) <= 24.0:
                    return True
            return False

        matched_bodies = [b for b in bodies if body_has_silver_head(b)]
        if matched_bodies:
            matched_bodies.sort(key=lambda b: b[1][4] + b[1][1] * 0.8, reverse=True)
            _, (x, y, w, h, area), _ = matched_bodies[0]
            best = (0.0, matched_bodies[0][0], (x, y, w, h, area))
        labels = labels2
        method = "silver_gray_body"
        if best is None and heads:
            # 银白棋子与浅色圆盘粘连时，改由独立的圆形头部 + 固定头身几何推算底面中心
            # 大头圆优先（棋子头部约 36~38px 直径，比表情/装饰圆点更可靠）
            heads.sort(key=lambda item: item[1][4], reverse=True)
            hi, (hx, hy, hw, hh, ha), (hcx, hcy) = heads[0]
            return PieceDetection(base=Point(hcx + 2.4, hcy + 108.0), confidence=0.88,
                                  method="silver_head_geometry", bbox=None)
    if best is None:
        return None
    i = best[1]
    x, y, w, h, area = best[2]
    ys, xs = np.where(labels == i)
    ymax = int(ys.max())
    band = ys >= ymax - max(4, int(h * 0.08))
    bx = float(xs[band].mean())
    by = float(ymax) - 0.5
    conf = float(min(0.98, 0.72 + min(area, 3000) / 15000.0))
    return PieceDetection(base=Point(bx, by), confidence=conf, method=method, bbox=None)


def _quad_from_region(ys: np.ndarray, xs: np.ndarray) -> tuple[float, float, float]:
    """返回区域中心与实心度。

    对菱形、椭圆、圆盘等凸的顶面，最宽水平行位于中心高度附近：以最宽若干行的
    左右端点中点均值作为中心，比极值点平均更不受单像素毛刺和侧面粘连影响。
    """
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    x, y, w, h = int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    widths = []
    for yy in range(y, y + h):
        row = xs[ys == yy]
        if row.size == 0:
            continue
        widths.append((yy, int(row.max() - row.min() + 1), float((row.min() + row.max()) / 2.0)))
    if not widths:
        return float(x + w / 2.0), float(y + h / 2.0), 0.0
    max_w = max(item[1] for item in widths)
    selected = [item for item in widths if item[1] >= 0.95 * max_w]
    cx = float(np.mean([item[2] for item in selected]))
    cy = float(np.mean([item[0] for item in selected]))
    hull = cv2.convexHull(pts)
    area = float(cv2.contourArea(hull))
    rect_area = max(1.0, float(w * h))
    return cx, cy, area / rect_area



def _is_shadow_region(frame_bgr: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> bool:
    """地面阴影约等于背景色乘以 0.6~0.85，三通道比值几乎相同；据此排除阴影伪顶面。"""
    if len(xs) == 0:
        return True
    mean = frame_bgr[ys, xs].astype(np.float32).mean(axis=0)
    y_mid = int(np.median(ys))
    edge = np.concatenate([frame_bgr[y_mid, :12], frame_bgr[y_mid, -12:]], axis=0).astype(np.float32)
    bg = np.median(edge, axis=0)
    if np.any(bg <= 1):
        return False
    # 与背景色几乎相同的亮色块（背景渐变/光晕）也不是方块顶面
    if float(np.linalg.norm(mean - bg)) < 25.0:
        return True
    ratios = mean / bg
    return bool(np.all(ratios >= 0.55) and np.all(ratios <= 0.88) and np.ptp(ratios) <= 0.045)


def _locate_target_by_dot(frame_bgr: np.ndarray, piece: PieceDetection) -> TargetDetection | None:
    """纹理顶面没有整块平坦色区时的兜底：寻找顶面中央的小白点。"""
    H, W = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    mask = ((v > 225) & (s < 40)).astype(np.uint8)
    mask[: max(85, H // 14), :] = 0
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    pb = piece.base
    cands = []
    for i in range(1, n):
        x, y, w, h, area = (int(q) for q in stats[i])
        if not (45 <= area <= 650 and 10 <= w <= 46 and 6 <= h <= 40):
            continue
        aspect = w / max(h, 1)
        fill = area / max(w * h, 1)
        # 真正的中心白点是实心的椭圆标记（实测填充率 >=0.74）；杯身字样/反光只是
        # 细长或带缺口的亮斑（3389 分终局误点的填充率仅 0.56），不能因为面积更大就被选中。
        # 游戏画在顶面中心的白色标记始终是横向椭圆（实测宽高比约 1.65~1.9）；
        # 方块侧面的圆形/眼睛印花中心可能近白且填充率够高，但宽高比偏小
        # （2026-12-30 主屏 552×1040 实测：白色方块侧面印花中心宽高比仅 0.78）。
        if not (1.25 <= aspect <= 2.4 and fill >= 0.70):
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        dist = float(np.hypot(cx - pb.x, cy - pb.y))
        # 真正的下一目标白点在棋子明显上方（实测 >80px）；贴近棋子或下方的白点属于当前方块/旧方块/表情
        # 小圆凳等近处目标的中心白点可能只在棋子上方约60px；旧方块/表情假点实测都在55px以内
        if dist < 60 or cy > pb.y - 55:
            continue
        # 画面上部是标题栏/暂停按钮/分数数字等 UI，不属于方块顶面白点
        if cy < 0.30 * H:
            continue
        # 周围应是非白、非背景的方块表面；排除悬浮在空白背景上的白色 UI 点
        r0 = max(10, int(max(w, h) * 0.9))
        yy0, yy1 = max(0, int(cy) - r0), min(H, int(cy) + r0 + 1)
        xx0, xx1 = max(0, int(cx) - r0), min(W, int(cx) + r0 + 1)
        patch = frame_bgr[yy0:yy1, xx0:xx1].reshape(-1, 3).astype(np.float32)
        # 方块表面中位色应与背景（边缘中位色）差别明显
        edge = np.concatenate([frame_bgr[yy0:yy1, :10].reshape(-1, 3), frame_bgr[yy0:yy1, -10:].reshape(-1, 3)], axis=0).astype(np.float32)
        bg = np.median(edge, axis=0)
        # 白点周围至少 30% 的局部像素应与背景有明显色差（方块表面）；
        # 浅色屋顶/木纹与背景色差较小也适用，纯背景上的亮点/UI 会被排除
        diffs = np.linalg.norm(patch - bg, axis=1)
        if float(np.mean(diffs > 12.0)) < 0.30:
            continue
        conf = float(min(0.92, 0.74 + fill * 0.12 + min(area, 300) / 3000.0))
        cands.append((conf, cx, cy, area))
    if not cands:
        return None
    # 取面积较大的圆点优先（文字笔画 fill 较低已过滤）
    cands.sort(key=lambda t: (t[3], t[0]), reverse=True)
    conf, cx, cy, area = cands[0]
    return TargetDetection(center=Point(cx, cy), confidence=conf, kind="white_dot", method="bright_center_dot")


def _locate_target_by_dark_silhouette(frame_bgr: np.ndarray, piece: PieceDetection) -> TargetDetection | None:
    """深色纹理方块（如大理石）兜底：用六边形轮廓左/右/上顶点推顶面菱形中心。

    等轴测立方体的剪影是六边形，顶面菱形的左右两角就是剪影最左/最右的较上顶点，
    两点中点等于顶面中心（对角线互相平分）。
    """
    H, W = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    mask = (v < 150).astype(np.uint8)
    mask[:110, :] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    pb = piece.base
    cands = []
    for i in range(1, n):
        x, y, w, h, area = (int(q) for q in stats[i])
        if area < 3500 or area > 90000 or w < 110 or h < 80:
            continue
        # 排除当前站立/下方的支撑方块
        if x - 6 <= pb.x <= x + w + 6 and y - 6 <= pb.y <= y + h + 6:
            continue
        comp = (labels == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(cnt)
        # 只接受接近凸实心剪影的深色块。白/灰方块的深灰侧面只是局部带状区域，
        # 轮廓转速后的凸包会混入亮顶面/背景，实心度明显偏低；真正的深色方块
        # （包括带圆孔花纹的深灰方块）实心度在 0.81 以上。
        hull_mask = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(hull_mask, hull, 1)
        hull_area = int(hull_mask.sum())
        if hull_area <= 0 or area / hull_area < 0.79:
            continue
        peri = cv2.arcLength(hull, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(hull, 0.025 * peri, True).reshape(-1, 2)
        if not (5 <= len(approx) <= 7):
            continue
        pts = approx.astype(np.float32)
        # 最左与最右顶点中取 y 较小者（剪影左右上角）
        left_pts = pts[np.isclose(pts[:, 0], pts[:, 0].min(), atol=2.0)]
        right_pts = pts[np.isclose(pts[:, 0], pts[:, 0].max(), atol=2.0)]
        if len(left_pts) == 0 or len(right_pts) == 0:
            continue
        lp = left_pts[np.argmin(left_pts[:, 1])]
        rp = right_pts[np.argmin(right_pts[:, 1])]
        top_y = float(pts[:, 1].min())
        if abs(float(lp[1]) - float(rp[1])) > max(12.0, 0.12 * h):
            continue
        if abs(float(lp[1]) - top_y) < 0.12 * h:
            continue
        cx = float((lp[0] + rp[0]) / 2.0)
        cy = float((lp[1] + rp[1]) / 2.0)
        if cy > pb.y - 60:
            continue
        dist = float(np.hypot(cx - pb.x, cy - pb.y))
        if dist < 50:
            continue
        conf = float(min(0.90, 0.78 + area / 120000.0))
        cands.append((dist, conf, cx, cy, x, y, w, h))
    if not cands:
        return None
    cands.sort(key=lambda item: item[0])
    dist, conf, cx, cy, x, y, w, h = cands[0]
    return TargetDetection(center=Point(cx, cy), confidence=conf, kind="dark_silhouette_top",
                           bbox=Rect(int(x), int(y), int(w), int(h)),
                           method="dark_silhouette_hexagon_top_face_center")

def locate_target(frame_bgr: np.ndarray, piece: PieceDetection | None = None) -> TargetDetection | None:
    if piece is None:
        return None
    H, W = frame_bgr.shape[:2]
    top = max(80, H // 15)
    q = (frame_bgr // 16).astype(np.int16)
    key = (q[:, :, 0].astype(np.int32) << 8) | (q[:, :, 1].astype(np.int32) << 4) | q[:, :, 2].astype(np.int32)
    key[:top, :] = -1
    border = np.concatenate([key[top:, :12].ravel(), key[top:, -12:].ravel(), key[top:top + 30, :].ravel()])
    vals, counts = np.unique(border[border >= 0], return_counts=True)
    bg_bins = set(int(v) for v in vals[counts > len(border) * 0.05])
    pb = piece.base
    raw = []
    shape_bonus = lambda sol: (0.10 if (0.42 <= sol <= 0.62 or 0.68 <= sol <= 0.90) else 0.0)
    vals, counts = np.unique(key[key >= 0], return_counts=True)
    for binv, cnt in zip(vals, counts):
        if int(binv) in bg_bins or cnt < 900 or cnt > 110000:
            continue
        mask = (key == int(binv)).astype(np.uint8)
        # 同一色块在 4px 内相邻/被细纹分隔的片段合并为一个候选区域（如纸箱被胶带分成两半）
        dil = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        n, labels_d, stats_d, _ = cv2.connectedComponentsWithStats(dil, 8)
        for i in range(1, n):
            x, y, w, h, _ = (int(v) for v in stats_d[i])
            comp = ((labels_d == i) & (mask > 0))
            area = int(comp.sum())
            if area < 900 or w < 50 or h < 25 or w > int(W * 0.90) or h > int(H * 0.38):
                continue
            if not (0.45 <= w / h <= 4.5):
                continue
            # 只有当前站立方块（其顶面像素紧邻棋子底面 8px 内）才排除；相邻目标方块即使 bbox 接近也不排除
            pxi, pyi = int(round(pb.x)), int(round(pb.y))
            wx0, wx1 = max(0, pxi - 8), min(W, pxi + 9)
            wy0, wy1 = max(0, pyi - 8), min(H, pyi + 9)
            if comp[wy0:wy1, wx0:wx1].any():
                continue
            ys, xs = np.where(comp)
            if _is_shadow_region(frame_bgr, ys, xs):
                continue
            cx, cy, solidity = _quad_from_region(ys, xs)
            if not (0.30 <= solidity <= 0.93):
                continue
            if not (0 <= cx < W):
                continue
            if cy > pb.y + 20.0 or cy < 0.24 * H:
                continue
            dist = float(np.hypot(cx - pb.x, cy - pb.y))
            if dist < 35.0:
                continue
            conf = float(min(0.96, 0.55 + area / 40000.0 + shape_bonus(solidity)))
            raw.append((dist, conf, cx, cy, x, y, w, h, area, solidity))
    candidates = list(raw)

    # 去掉处在另一个更高顶面正下方的侧面/底座区域（与更高候选水平重叠较大且中心明显更低）
    filtered = []
    for idx, a in enumerate(candidates):
        is_side = False
        ax0, ay0, aw, ah = a[4], a[5], a[6], a[7]
        ax1 = ax0 + aw
        for j, b in enumerate(candidates):
            if j == idx:
                continue
            bx0, by0, bw, bh = b[4], b[5], b[6], b[7]
            bx1 = bx0 + bw
            overlap = max(0.0, min(ax1, bx1) - max(ax0, bx0))
            if aw > 0 and overlap / aw > 0.40 and b[3] < a[3] - 25.0 and b[1] >= a[1] * 0.60:
                is_side = True
                break
        if not is_side:
            filtered.append(a)
    candidates = filtered

    dot = _locate_target_by_dot(frame_bgr, piece)
    if dot is not None:
        return dot
    dark_t = _locate_target_by_dark_silhouette(frame_bgr, piece)
    if dark_t is not None:
        return dark_t
    if not candidates:
        return None

    # 不同量化色段若给出几乎相同的中心，互相印证并提升置信度
    reinforced = []
    for idx, c in enumerate(candidates):
        votes = 0
        for j, d in enumerate(candidates):
            if j == idx:
                continue
            if float(np.hypot(d[2] - c[2], d[3] - c[3])) <= 8.0:
                votes += 1
        bonus = 0.04 * min(votes, 3)
        reinforced.append((c[0], min(0.96, c[1] + bonus)) + c[2:])
    candidates = reinforced
    candidates.sort(key=lambda t: (round(t[1], 3), -round(t[0], 1)), reverse=True)
    dist, conf, cx, cy, x, y, w, h, area, solidity = candidates[0]
    if conf < 0.55:
        return None
    kind = "round_top_face" if solidity >= 0.68 else "flat_top_face"
    return TargetDetection(center=Point(cx, cy), confidence=conf, kind=kind,
                           bbox=Rect(int(x), int(y), int(w), int(h)),
                           method="quantized_flat_region_extremes")


def _looks_like_menu(frame_bgr: np.ndarray) -> bool:
    """首页特征：下半区存在绿色三角形开始按钮（高饱和亮绿小连通域）。"""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    hgt, wid = frame_bgr.shape[:2]
    mask = ((h > 35) & (h < 90) & (s > 80) & (v > 80)).astype(np.uint8)
    mask[: int(hgt * 0.55), :] = 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    for i in range(1, n):
        x, y, w, hh, area = (int(q) for q in stats[i])
        if not (150 <= area <= 4000 and 0.45 <= w / max(hh, 1) <= 2.0 and y > hgt * 0.55):
            continue
        # 首页的绿色是白色胶囊按钮里的朝右三角；要求绿色块周围存在大量高亮白色区域
        x0, y0 = max(0, x - 28), max(0, y - 28)
        x1, y1 = min(wid, x + w + 28), min(hgt, y + hh + 28)
        patch = frame_bgr[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        white = (patch.min(axis=2) > 232).mean()
        if white >= 0.30:
            return True
    return False


def _uniform_panel_bbox(frame_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """找画面上半区的大块低饱和浅色矩形面板（教学浮层或弹窗）。"""
    hgt, wid = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    # 背景采样：每行左右边缘 8 像素中位数
    edge = np.concatenate([frame_bgr[:, :8].astype(np.int16), frame_bgr[:, -8:].astype(np.int16)], axis=1)
    bg = np.median(edge, axis=1)[:, None, :]  # (H,1,3)
    diff = np.max(np.abs(frame_bgr.astype(np.int16) - bg), axis=2)
    mask = ((s < 32) & (v > 200) & (diff > 4) & (diff < 70)).astype(np.uint8)
    mask[: int(hgt * 0.12), :] = 0
    mask[int(hgt * 0.5):, :] = 0
    mask[:, : int(wid * 0.1)] = 0
    mask[:, int(wid * 0.9):] = 0
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = (int(q) for q in stats[i])
        if area < 12000 or w < 150 or h < 70:
            continue
        fill = area / max(w * h, 1)
        aspect = w / max(h, 1)
        if fill >= 0.80 and 1.1 <= aspect <= 4.5:
            # UI 弹窗/教学面板应是水平居中的宽矩形；排除游戏里的白色圆柱/方块
            cx = x + w / 2.0
            if w >= 0.34 * wid and h >= 0.07 * hgt and 0.35 * wid <= cx <= 0.65 * wid:
                if best is None or area > best[0]:
                    best = (area, x, y, w, h)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def _panel_is_tutorial(bbox: tuple[int, int, int, int], frame_shape: tuple[int, ...]) -> bool:
    """当前真实窗口尺寸下的教学浮层位置（x165..494,y280..463, 661x1242）。按比例容差判断。"""
    x, y, w, h = bbox
    H, W = frame_shape[:2]
    return (0.22 * W <= x <= 0.27 * W and 0.21 * H <= y <= 0.25 * H
            and 0.46 * W <= w <= 0.53 * W and 0.135 * H <= h <= 0.165 * H)


def locate_support_block(frame_bgr: np.ndarray, piece: PieceDetection | None) -> TargetDetection | None:
    """定位棋子当前站立的方块顶面中心，用于计算落点相对方块中心的偏差。"""
    if piece is None:
        return None
    frame_bgr = normalize_frame(frame_bgr)
    H, W = frame_bgr.shape[:2]
    top = max(80, H // 15)
    pb = piece.base
    q = (frame_bgr // 16).astype(np.int16)
    key = (q[:, :, 0].astype(np.int32) << 8) | (q[:, :, 1].astype(np.int32) << 4) | q[:, :, 2].astype(np.int32)
    key[:top, :] = -1
    vals, counts = np.unique(key[key >= 0], return_counts=True)
    best = None
    for binv, cnt in zip(vals, counts):
        if cnt < 1500 or cnt > 90000:
            continue
        mask = (key == int(binv)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < 1800 or w < 110 or h < 35 or w > int(W * 0.85) or h > int(H * 0.4):
                continue
            if not (0.75 <= w / h <= 4.0):
                continue
            if not (x - 16 <= pb.x <= x + w + 16 and y - 16 <= pb.y <= y + h + 16):
                continue
            ys, xs = np.where(labels == i)
            if _is_shadow_region(frame_bgr, ys, xs):
                continue
            cx, cy, solidity = _quad_from_region(ys, xs)
            if not (0.40 <= solidity <= 0.82):
                continue
            # 支撑方块顶面中心应在棋子底面附近或上方；中心明显低于棋子底面的大概率是旁边的方块
            if cy > pb.y + 20.0:
                continue
            conf = float(min(0.96, 0.55 + area / 40000.0 + (0.1 if 0.42 <= solidity <= 0.62 else 0.0)))
            # 优先中心离棋子近的、置信度高的支撑顶面
            dist = ((cx - pb.x) ** 2 + (cy - pb.y) ** 2) ** 0.5
            score = conf * 100.0 - dist
            if best is None or score > best[0]:
                best = (score, TargetDetection(center=Point(cx, cy), confidence=conf, kind="support_block", method="quantized_flat_region_extremes"))
    return None if best is None else best[1]

def analyze_frame(frame_bgr: np.ndarray, timestamp: float | None = None, prev_phase: GamePhase | None = None) -> PerceptionResult:
    ts = time.time() if timestamp is None else timestamp
    raw_shape = (frame_bgr.shape[0], frame_bgr.shape[1])
    frame_bgr = normalize_frame(frame_bgr)
    piece = locate_piece(frame_bgr)
    target = locate_target(frame_bgr, piece) if piece is not None else None
    reasons = []
    phase = GamePhase.UNKNOWN
    phase_conf = 0.0
    panel = _uniform_panel_bbox(frame_bgr)
    tutorial = panel is not None and _panel_is_tutorial(panel, frame_bgr.shape)
    unexpected_panel = panel is not None and not tutorial
    menu_like = _looks_like_menu(frame_bgr)
    if menu_like and piece is not None:
        # 游戏中白色商店门头的绿色 logo 会被菜单检测误命中；只要左上角还有正常得分数字，就不是首页/结算页
        try:
            if score_ocr.read_score(frame_bgr) is not None:
                menu_like = False
        except Exception:
            pass
    if menu_like:
        phase = GamePhase.MENU
        phase_conf = 0.95
        reasons.append("start_button_detected")
    elif piece is None and panel is not None:
        # 没有棋子且有居中浅色面板：结算/失败界面（具体文案识别后续由正式感知增强）
        phase = GamePhase.GAME_OVER
        phase_conf = 0.75
        reasons.append("piece_missing_with_overlay")
    elif unexpected_panel:
        phase = GamePhase.POPUP
        phase_conf = 0.9
        reasons.append("unexpected_overlay_panel")
    elif piece is not None and target is not None:
        phase = GamePhase.READY
        phase_conf = min(piece.confidence, target.confidence)
    elif piece is None:
        reasons.append("piece_not_found")
    else:
        reasons.append("target_not_found")
    return PerceptionResult(phase=phase, timestamp=ts, frame_shape=raw_shape,
                            piece=piece, target=target, phase_confidence=phase_conf, reasons=reasons,
                            debug={"quick_vision": True})


def annotate(frame_bgr: np.ndarray, result: PerceptionResult) -> np.ndarray:
    out = normalize_frame(frame_bgr).copy()
    if result.piece is not None:
        p = result.piece.base
        cv2.circle(out, (int(round(p.x)), int(round(p.y))), 6, (0, 0, 255), -1)
        cv2.putText(out, f"P {result.piece.confidence:.2f}", (int(p.x) + 8, int(p.y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    if result.target is not None:
        t = result.target.center
        cv2.circle(out, (int(round(t.x)), int(round(t.y))), 6, (255, 0, 0), -1)
        cv2.putText(out, f"T {result.target.confidence:.2f}", (int(t.x) + 8, int(t.y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2)
    if result.piece is not None and result.target is not None:
        p, t = result.piece.base, result.target.center
        cv2.line(out, (int(p.x), int(p.y)), (int(t.x), int(t.y)), (0, 180, 0), 2)
        d = ((p.x - t.x) ** 2 + (p.y - t.y) ** 2) ** 0.5
        cv2.putText(out, f"d={d:.1f}px phase={result.phase.value}", (14, out.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()
    img = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    res = analyze_frame(img)
    print(res.phase, res.piece, res.target, res.reasons)
    if res.ready:
        print("distance", ((res.piece.base.x - res.target.center.x) ** 2 + (res.piece.base.y - res.target.center.y) ** 2) ** 0.5)
    if args.output:
        vis = annotate(img, res)
        ok, buf = cv2.imencode(".png", vis)
        buf.tofile(args.output)
        print("saved", args.output)
