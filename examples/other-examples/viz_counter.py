import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cm, colors

from em_ray_tracer.constants import get_default_dtype


def _eval_B(field, x, y, z):
    """|B| and components from the splined field at flat coordinate tensors."""
    with torch.no_grad():
        _, B, _ = field.evaluate(x, y, z)
    return B


def plot_field_3d(lens, trace=None, n=70, max_rays=40, cmap="viridis"):
    """Semi-3D view of the splined B field of a FieldLens: the y=0 and x=0 slice planes
    coloured by |B|, with the traced rays in 3D, plus the on-axis profile."""
    f = lens.field
    if f.splined is None:
        f.setup()
    z0 = float(lens.z)  # lens.evaluate uses z - lens.z, so lab z = local z + lens.z
    eps = 1e-9  # stay just inside the spline's range
    gx, gy, gz = f.grid
    xs = torch.linspace(float(gx[0]) + eps, float(gx[-1]) - eps, n, dtype=get_default_dtype())
    ys = torch.linspace(float(gy[0]) + eps, float(gy[-1]) - eps, n, dtype=get_default_dtype())
    zs = torch.linspace(float(gz[0]) + eps, float(gz[-1]) - eps, n, dtype=get_default_dtype())

    def slice_B(a, b, plane):
        """|B| on a plane; a is the transverse axis, b is z (both 1-D)."""
        A, Z = torch.meshgrid(a, b, indexing="ij")
        zero = torch.zeros_like(A)
        x, y = (A, zero) if plane == "xz" else (zero, A)
        B = _eval_B(f, x.reshape(-1), y.reshape(-1), Z.reshape(-1))
        return A.numpy(), Z.numpy(), B.norm(dim=-1).reshape(A.shape).numpy()

    Ax, Zx, Bxz = slice_B(xs, zs, "xz")  # plane y = 0
    Ay, Zy, Byz = slice_B(ys, zs, "yz")  # plane x = 0

    vmax = max(Bxz.max(), Byz.max())
    norm = colors.Normalize(0, vmax)
    mm = 1e3

    fig = plt.figure(figsize=(14, 6.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")

    # axes: horizontal = z, then x, y (all mm)
    ax.plot_surface(
        (Zx + z0) * mm,
        Ax * mm,
        np.zeros_like(Ax),
        facecolors=plt.get_cmap(cmap)(norm(Bxz)),
        rstride=1,
        cstride=1,
        shade=False,
        alpha=0.75,
        linewidth=0,
    )
    ax.plot_surface(
        (Zy + z0) * mm,
        np.zeros_like(Ay),
        Ay * mm,
        facecolors=plt.get_cmap(cmap)(norm(Byz)),
        rstride=1,
        cstride=1,
        shade=False,
        alpha=0.75,
        linewidth=0,
    )

    if trace is not None and trace.trajectory is not None:
        t = trace.trajectory
        zt = t.z.detach().numpy() * mm
        st = t.state.detach().reshape(len(zt), -1, 5).numpy()  # (K, rays, 5)
        step = max(1, st.shape[1] // max_rays)
        for k in range(0, st.shape[1], step):
            ax.plot(zt, st[:, k, 0] * mm, st[:, k, 2] * mm, color="crimson", lw=0.8)

    ax.set_xlabel("z [mm]")
    ax.set_ylabel("x [mm]")
    ax.set_zlabel("y [mm]")
    ax.set_title("|B| on the y=0 and x=0 planes (splined field)")
    ax.view_init(elev=22, azim=-60)
    fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, pad=0.08, label="|B| [T]"
    )

    # on-axis profile
    ax2 = fig.add_subplot(1, 2, 2)
    zero = torch.zeros_like(zs)
    B = _eval_B(f, zero, zero, zs).numpy()
    for i, name in enumerate(("Bx", "By", "Bz")):
        ax2.plot((zs.numpy() + z0) * mm, B[:, i], label=name)
    ax2.set_xlabel("z [mm]")
    ax2.set_ylabel("B on axis [T]")
    ax2.set_title("On-axis field: Bx, By should be ~0")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return fig
