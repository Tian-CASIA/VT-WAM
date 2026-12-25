from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io import BytesIO
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
import numpy as np
from PIL import Image

def cosine_sim(a, b, eps=1e-5):
    assert a.shape==b.shape
    raw_shape=a.shape
    channel=raw_shape[-1]
    a=a.reshape(-1,channel)
    b=b.reshape(-1,channel)
    
    na = np.linalg.norm(a,axis=-1)
    nb = np.linalg.norm(b,axis=-1)
    sim=np.zeros((a.shape[0],))

    sim[ (na < eps) | (nb < eps)]=np.nan
    valid_mask = ~( (na < eps) | (nb < eps))
    div=na * nb
    div[~valid_mask] = eps
    sim[valid_mask] = ((a[:,None,:]@b[:,:,None])[...,0,0] / div)[valid_mask]
    sim=np.clip(sim,-1,1)
    return sim.reshape(raw_shape[:-1])

def tactile_cosine_sim(a, b, eps=1e-2,do_reduct=True):
    """
    t,h,w,6 -> t,h,w,2 # do_reduct=False
    t,h,w,6 -> t # do_reduct=True
    """
    assert a.shape==b.shape and a.shape[-1]==6 and b.shape[-1]==6
    sims=np.zeros((*a.shape[:-1],2))
    al,ar=a[...,:3],a[...,3:]
    bl,br=b[...,:3],b[...,3:]
    sims[...,0]=cosine_sim(al,bl,eps=eps)
    sims[...,1]=cosine_sim(ar,br,eps=eps)
    if not do_reduct:
        return sims
    sim = np.nanmean(sims, axis=tuple(range(1, sims.ndim)))
    return sim

def plot_tactile_grids_v1(pred, gt, save_path):
    """

    # "pred" and "gt" are both torch.Size([1, 8, 6, 36, 20]) BTCHW
    "pred" and "gt" are both torch.Size([36, 20, 6]) BTCHW
    """
    assert pred.shape == gt.shape==(35, 20, 6), f"expected pred and gt to be of shape (35, 20, 6), but got {pred.shape} and {gt.shape}"
    assert isinstance(pred, np.ndarray) and isinstance(gt, np.ndarray)

    x = np.linspace(-8.5, 8.5, 20)
    y = np.linspace(30, 0, 35)
    X, Y = np.meshgrid(x, y)
    grid = np.stack([X, Y], axis=-1)
    left_tactile_pred = pred[:, :, :3]
    right_tactile_pred = pred[:, :, 3:]
    left_tactile_gt = gt[:, :, :3]
    right_tactile_gt = gt[:, :, 3:]

    color_gt='blue'
    color_pred='red'
    quiver_scale=0.8
    quiver_alpha=0.5
    quiver_width=0.003

    fig, axs = plt.subplots(2, 2, figsize=(16, 14), sharex=True, sharey=True)

    axs[0].scatter(grid[..., 0], grid[..., 1], color='k', s=10, alpha=0.3)
    axs[0].quiver(grid[..., 0], grid[..., 1], left_tactile_gt[..., 0], left_tactile_gt[..., 1],
                    color=color_gt, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Left GT',alpha=quiver_alpha)
    axs[0].quiver(grid[..., 0], grid[..., 1], left_tactile_pred[..., 0], left_tactile_pred[..., 1],
                    color=color_pred, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Left Pred',alpha=quiver_alpha)
    axs[0].set_title('Left Hand (GT & Pred)')
    axs[0].set_xlabel('X')
    axs[0].set_ylabel('Y')
    handles, labels = axs[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axs[0].legend(by_label.values(), by_label.keys())

    axs[1].scatter(grid[..., 0], grid[..., 1], color='k', s=10, alpha=0.3)
    axs[1].quiver(grid[..., 0], grid[..., 1], right_tactile_gt[..., 0], right_tactile_gt[..., 1],
                    color=color_gt, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Right GT',alpha=quiver_alpha)
    axs[1].quiver(grid[..., 0], grid[..., 1], right_tactile_pred[..., 0], right_tactile_pred[..., 1],
                    color=color_pred, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Right Pred',alpha=quiver_alpha)
    axs[1].set_title('Right Hand (GT & Pred)')
    axs[1].set_xlabel('X')
    handles, labels = axs[1].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axs[1].legend(by_label.values(), by_label.keys())

    axs[1, 0].scatter(grid[..., 0], grid[..., 1], color='k', s=10, alpha=0.3)
    axs[1, 0].quiver(grid[..., 0], grid[..., 1], left_tactile_gt[..., 0], left_tactile_gt[..., 1],
                    color=color_gt, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Left GT')
    axs[1, 0].set_title('Left Hand GT Only')
    axs[1, 0].set_xlabel('X')
    axs[1, 0].set_ylabel('Y')
    axs[1, 0].legend()

    axs[1, 1].scatter(grid[..., 0], grid[..., 1], color='k', s=10, alpha=0.3)
    axs[1, 1].quiver(grid[..., 0], grid[..., 1], right_tactile_gt[..., 0], right_tactile_gt[..., 1],
                    color=color_gt, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Right GT')
    axs[1, 1].set_title('Right Hand GT Only')
    axs[1, 1].set_xlabel('X')
    axs[1, 1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_tactile_grids_v2(pred, gt, save_path):
    """

    # "pred" and "gt" are both torch.Size([1, 8, 6, 36, 20]) BTCHW
    "pred" and "gt" are both torch.Size([36, 20, 6]) BTCHW
    """
    assert pred.shape == gt.shape==(35, 20, 6), f"expected pred and gt to be of shape (35, 20, 6), but got {pred.shape} and {gt.shape}"
    assert isinstance(pred, np.ndarray) and isinstance(gt, np.ndarray)

    x = np.linspace(-8.5, 8.5, 20)
    y = np.linspace(30, 0, 35)
    X, Y = np.meshgrid(x, y)
    grid = np.stack([X, Y], axis=-1)
    left_tactile_pred = pred[:, :, :3]
    right_tactile_pred = pred[:, :, 3:]
    left_tactile_gt = gt[:, :, :3]
    right_tactile_gt = gt[:, :, 3:]

    color_gt='blue'
    color_pred='red'
    quiver_scale=0.8
    quiver_alpha=0.5
    quiver_width=0.003

    nr,nc=1,2
    fig, axs = plt.subplots(nr, nc, figsize=(6*nc, 10*nr), sharex=True, sharey=True)

    axs[0].scatter(grid[..., 0], grid[..., 1], color='k', s=10, alpha=0.3)
    axs[0].quiver(grid[..., 0], grid[..., 1], left_tactile_gt[..., 0], left_tactile_gt[..., 1],
                    color=color_gt, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Left GT',alpha=quiver_alpha)
    axs[0].quiver(grid[..., 0], grid[..., 1], left_tactile_pred[..., 0], left_tactile_pred[..., 1],
                    color=color_pred, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Left Pred',alpha=quiver_alpha)
    axs[0].set_title('Left Hand (GT & Pred)')
    axs[0].set_xlabel('X')
    axs[0].set_ylabel('Y')
    handles, labels = axs[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axs[0].legend(by_label.values(), by_label.keys())

    axs[1].scatter(grid[..., 0], grid[..., 1], color='k', s=10, alpha=0.3)
    axs[1].quiver(grid[..., 0], grid[..., 1], right_tactile_gt[..., 0], right_tactile_gt[..., 1],
                    color=color_gt, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Right GT',alpha=quiver_alpha)
    axs[1].quiver(grid[..., 0], grid[..., 1], right_tactile_pred[..., 0], right_tactile_pred[..., 1],
                    color=color_pred, angles='xy', scale_units='xy', scale=quiver_scale, width=quiver_width, label='Right Pred',alpha=quiver_alpha)
    axs[1].set_title('Right Hand (GT & Pred)')
    axs[1].set_xlabel('X')
    handles, labels = axs[1].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axs[1].legend(by_label.values(), by_label.keys())

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def _tactile_quiver_build_figure_and_update(
    pred,
    gt,
    plt_gt,
    plt_pred,
    *,
    legend_first: str | None = None,
    legend_second: str | None = None,
    title_middle: str | None = None,
    title_left: str | None = None,
    title_right: str | None = None,
    legend_fontsize: float | None = None,
    hide_axes: bool = False,
    axis_start_zero: bool = False,
    color_gt: str | None = None,
    color_pred: str | None = None,
    figure_size: tuple[float, float] | None = None,
    quiver_scale: float | None = None,
    quiver_width: float | None = None,
    quiver_alpha: float | None = None,
    show_frame_index_in_title: bool = True,
    title_fontsize: float | None = None,
    subplots_wspace: float | None = None,
):
    """Build quiver plot and ``update(i)`` shared by MP4/GIF animations and ``tactile_quiver_frames_to_pil``.

    ``legend_first`` / ``legend_second`` correspond to ``pred`` / ``gt`` labels.
    When ``title_left`` and ``title_right`` are given, subplots use those titles and legends keep matching short labels.
    ``hide_axes`` hides ticks and labels while preserving square spines with ``set_aspect("equal")``.
    """
    assert isinstance(pred, np.ndarray) and isinstance(gt, np.ndarray), "pred and gt must be np.ndarray"
    assert pred.ndim == 4 and gt.ndim == 4, f"expected (T,35,20,6), got {pred.shape} / {gt.shape}"
    assert pred.shape == gt.shape and pred.shape[1:] == (35, 20, 6), (
        f"expected pred/gt same (T,35,20,6), got pred={pred.shape} gt={gt.shape}"
    )
    assert plt_gt or plt_pred
    T = pred.shape[0]
    _both = plt_gt and plt_pred
    if _both:
        fn = (legend_first or "Pred").strip()
        sn = (legend_second or "GT").strip()
        _ttl = (title_middle or f"{sn} & {fn}").strip()
        if title_left is not None and title_right is not None:
            _lab_l_gt = _lab_r_gt = sn
            _lab_l_pr = _lab_r_pr = fn
        else:
            _lab_l_gt = f"Left {sn}"
            _lab_r_gt = f"Right {sn}"
            _lab_l_pr = f"Left {fn}"
            _lab_r_pr = f"Right {fn}"
    elif plt_gt:
        sn = (legend_second or "GT").strip()
        _ttl = (title_middle or sn).strip()
        _lab_l_gt = f"Left {sn}"
        _lab_r_gt = f"Right {sn}"
        _lab_l_pr = "Left"
        _lab_r_pr = "Right"
    else:
        fn = (legend_first or "Pred").strip()
        _ttl = (title_middle or fn).strip()
        _lab_l_gt = "Left"
        _lab_r_gt = "Right"
        _lab_l_pr = f"Left {fn}"
        _lab_r_pr = f"Right {fn}"

    if axis_start_zero:
        x = np.arange(20, dtype=float)
        y = np.arange(35, dtype=float)
    else:
        x = np.linspace(-8.5, 8.5, 20)
        y = np.linspace(30, 0, 35)
    X, Y = np.meshgrid(x, y)

    color_gt = color_gt if color_gt is not None else "blue"
    color_pred = color_pred if color_pred is not None else "red"
    quiver_scale = 1.0 if quiver_scale is None else float(quiver_scale)
    quiver_alpha = 0.5 if quiver_alpha is None else float(quiver_alpha)
    quiver_width = 0.003 if quiver_width is None else float(quiver_width)

    if figure_size is not None:
        _fw, _fh = float(figure_size[0]), float(figure_size[1])
    else:
        _fw, _fh = (12, 9) if not _both else (10, 8)
    fig, axs = plt.subplots(1, 2, figsize=(_fw, _fh), sharex=True, sharey=True)

    if title_left is not None and title_right is not None:
        base_left, base_right = title_left, title_right
    else:
        base_left = f"Left Hand ({_ttl})"
        base_right = f"Right Hand ({_ttl})"

    _leg_kw: dict = {}
    if legend_fontsize is not None:
        _leg_kw["fontsize"] = float(legend_fontsize)

    _title_kw: dict = {}
    if title_fontsize is not None:
        _title_kw["fontsize"] = float(title_fontsize)

    for ax in axs:
        ax.scatter(X, Y, color="k", s=10, alpha=0.3)

    left_gt_qv = left_pred_qv = right_gt_qv = right_pred_qv = None
    if plt_gt:
        left_gt_qv = axs[0].quiver(
            X,
            Y,
            gt[0, :, :, 0],
            gt[0, :, :, 1],
            color=color_gt,
            angles="xy",
            scale_units="xy",
            scale=quiver_scale,
            width=quiver_width,
            alpha=quiver_alpha,
            label=_lab_l_gt,
        )
    if plt_pred:
        left_pred_qv = axs[0].quiver(
            X,
            Y,
            pred[0, :, :, 0],
            pred[0, :, :, 1],
            color=color_pred,
            angles="xy",
            scale_units="xy",
            scale=quiver_scale,
            width=quiver_width,
            alpha=quiver_alpha,
            label=_lab_l_pr,
        )
    axs[0].set_title(base_left, **_title_kw)
    if not hide_axes:
        axs[0].set_xlabel("X")
        axs[0].set_ylabel("Y")
    handles0, labels0 = axs[0].get_legend_handles_labels()
    by_label0 = dict(zip(labels0, handles0))
    axs[0].legend(
        by_label0.values(),
        by_label0.keys(),
        loc="upper right",
        frameon=True,
        fancybox=False,
        edgecolor="0.75",
        **_leg_kw,
    )

    if plt_gt:
        right_gt_qv = axs[1].quiver(
            X,
            Y,
            gt[0, :, :, 3],
            gt[0, :, :, 4],
            color=color_gt,
            angles="xy",
            scale_units="xy",
            scale=quiver_scale,
            width=quiver_width,
            alpha=quiver_alpha,
            label=_lab_r_gt,
        )
    if plt_pred:
        right_pred_qv = axs[1].quiver(
            X,
            Y,
            pred[0, :, :, 3],
            pred[0, :, :, 4],
            color=color_pred,
            angles="xy",
            scale_units="xy",
            scale=quiver_scale,
            width=quiver_width,
            alpha=quiver_alpha,
            label=_lab_r_pr,
        )

    axs[1].set_title(base_right, **_title_kw)
    if not hide_axes:
        axs[1].set_xlabel("X")
    handles1, labels1 = axs[1].get_legend_handles_labels()
    by_label1 = dict(zip(labels1, handles1))
    axs[1].legend(
        by_label1.values(),
        by_label1.keys(),
        loc="upper right",
        frameon=True,
        fancybox=False,
        edgecolor="0.75",
        **_leg_kw,
    )

    _paper_dual = bool(title_left is not None and title_right is not None and hide_axes)
    if hide_axes:
        for ax in axs:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(axis="both", which="both", length=0, labelsize=0)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.0)
                spine.set_edgecolor("0.25")
            if _paper_dual:
                ax.set_aspect("equal", adjustable="box")
            else:
                ax.set_aspect("equal")
        if _paper_dual:
            axs[0].set_anchor("E")
            axs[1].set_anchor("W")
            _w = float(subplots_wspace) if subplots_wspace is not None else 0.08
            fig.subplots_adjust(left=0.06, right=0.995, top=0.86, bottom=0.07, wspace=_w)
            setattr(fig, "_quiver_skip_tight_layout", True)

    def update(i):
        res = []
        if show_frame_index_in_title:
            axs[0].set_title(f"{base_left} — frame {i}", **_title_kw)
            axs[1].set_title(f"{base_right} — frame {i}", **_title_kw)
        else:
            axs[0].set_title(base_left, **_title_kw)
            axs[1].set_title(base_right, **_title_kw)
        res.append(axs[0].title)
        res.append(axs[1].title)
        if left_gt_qv is not None:
            left_gt_qv.set_UVC(gt[i, :, :, 0], gt[i, :, :, 1])
            res.append(left_gt_qv)
        if left_pred_qv is not None:
            left_pred_qv.set_UVC(pred[i, :, :, 0], pred[i, :, :, 1])
            res.append(left_pred_qv)
        if right_gt_qv is not None:
            right_gt_qv.set_UVC(gt[i, :, :, 3], gt[i, :, :, 4])
            res.append(right_gt_qv)
        if right_pred_qv is not None:
            right_pred_qv.set_UVC(pred[i, :, :, 3], pred[i, :, :, 4])
            res.append(right_pred_qv)
        return res

    return fig, update, T


def tactile_quiver_frames_to_pil(
    pred,
    gt,
    *,
    plt_gt=True,
    plt_pred=True,
    dpi=120,
    legend_first: str | None = None,
    legend_second: str | None = None,
    title_middle: str | None = None,
    **figure_kw,
):
    """Render quiver grids frame by frame as RGB ``PIL.Image`` of length ``T``."""
    _wspace = figure_kw.pop("subplots_wspace", None)
    fig, update, T = _tactile_quiver_build_figure_and_update(
        pred,
        gt,
        plt_gt,
        plt_pred,
        legend_first=legend_first,
        legend_second=legend_second,
        title_middle=title_middle,
        subplots_wspace=_wspace,
        **figure_kw,
    )
    if not getattr(fig, "_quiver_skip_tight_layout", False):
        plt.tight_layout()
        if _wspace is not None:
            fig.subplots_adjust(wspace=float(_wspace))
    frames: list[Image.Image] = []
    for i in range(T):
        update(i)
        bio = BytesIO()
        fig.savefig(bio, format="png", dpi=dpi, bbox_inches="tight")
        bio.seek(0)
        frames.append(Image.open(bio).convert("RGB"))
    plt.close(fig)
    return frames


def tactile_quiver_export_vector(
    pred,
    gt,
    *,
    out_paths,
    fmt: str,
    plt_gt: bool = True,
    plt_pred: bool = True,
    legend_first: str | None = None,
    legend_second: str | None = None,
    title_middle: str | None = None,
    frame_indices: list[int] | None = None,
    **figure_kw,
) -> None:
    """Write one ``.svg`` or ``.pdf`` per selected frame (matplotlib quiver).

    If ``frame_indices`` is ``None``, writes all ``T`` frames and ``len(out_paths)`` must equal ``T``.
    Otherwise ``frame_indices`` lists 0-based time indices into ``pred``/``gt`` and ``len(out_paths)``
    must match ``len(frame_indices)``.
    """
    if fmt not in ("svg", "pdf"):
        raise ValueError(f"fmt must be 'svg' or 'pdf', got {fmt!r}")
    _wspace = figure_kw.pop("subplots_wspace", None)
    fig, update, T = _tactile_quiver_build_figure_and_update(
        pred,
        gt,
        plt_gt,
        plt_pred,
        legend_first=legend_first,
        legend_second=legend_second,
        title_middle=title_middle,
        subplots_wspace=_wspace,
        **figure_kw,
    )
    if not getattr(fig, "_quiver_skip_tight_layout", False):
        plt.tight_layout()
        if _wspace is not None:
            fig.subplots_adjust(wspace=float(_wspace))
    npath = len(out_paths)
    if frame_indices is None:
        if npath != T:
            raise ValueError(f"out_paths length {npath} != T={T}")
        idxs = list(range(T))
    else:
        idxs = list(frame_indices)
        if npath != len(idxs):
            raise ValueError(f"out_paths length {npath} != len(frame_indices)={len(idxs)}")
        for i in idxs:
            if i < 0 or i >= T:
                raise ValueError(f"frame index {i} out of range for T={T}")
    for k, i in enumerate(idxs):
        update(i)
        fig.savefig(str(out_paths[k]), format=fmt, bbox_inches="tight")
    plt.close(fig)


def plot_tactile_grids_animation_v2(pred, gt, save_path,plt_gt=True,plt_pred=True,fps=8):
    """
    pred, gt: np.ndarray, shape = (T, 35, 20, 6).
      Channels: left (0->Ux_L, 1->Uy_L), right (3->Ux_R, 4->Uy_R).
    """
    fig, update, T = _tactile_quiver_build_figure_and_update(pred, gt, plt_gt, plt_pred)
    anim = FuncAnimation(fig, update, frames=T, interval=150, blit=False)
    plt.tight_layout()

    if save_path.lower().endswith(".mp4"):
        writer = FFMpegWriter(fps=fps)
    elif save_path.lower().endswith(".gif"):
        writer = PillowWriter(fps=fps)
    else:
        plt.close(fig)
        raise ValueError("save_path must end with .mp4 or .gif")

    anim.save(save_path, writer=writer, dpi=300)
    plt.close(fig)
