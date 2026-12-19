#!/usr/bin/env python3
"""ATE / RPE of a stamped trajectory (t x y z qx qy qz qw) against ground truth.

ATE: estimate poses associated to ground-truth stamps (nearest, max_dt), SE(3) Umeyama
alignment (no scale) over all pairs, RMSE of translation [m] (reproduces the paper's
Table IV from the bundled trajectories).
RPE: for sub-trajectory lengths of 10..50 % of the ground-truth path length, relative pose
error between pairs (i, j) with travelled GT distance ~ d; translation error in % of d,
rotation error in deg/m; RMSE over all pairs (in the spirit of rpg_trajectory_evaluation).
"""
import argparse
import sys

import numpy as np


def load(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1:4], data[:, 4:8]


def quat_to_rot(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def to_mat(p, q):
    out = []
    for pi, qi in zip(p, q):
        T = np.eye(4)
        T[:3, :3] = quat_to_rot(qi)
        T[:3, 3] = pi
        out.append(T)
    return np.array(out)


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cov = (dst - mu_d).T @ (src - mu_s) / len(src)
    U, _, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return R, mu_d - R @ mu_s


def associate(t_gt, t_est, max_dt):
    idx = np.clip(np.searchsorted(t_est, t_gt), 1, len(t_est) - 1)
    left = t_est[idx - 1]
    idx = np.where(np.abs(t_gt - left) < np.abs(t_est[idx] - t_gt), idx - 1, idx)
    ok = np.abs(t_est[idx] - t_gt) <= max_dt
    return np.nonzero(ok)[0], idx[ok]


def evaluate(gt_path, est_path, max_dt=0.02):
    t_g, p_g, q_g = load(gt_path)
    t_e, p_e, q_e = load(est_path)
    order = np.argsort(t_e)
    t_e, p_e, q_e = t_e[order], p_e[order], q_e[order]
    ig, ie = associate(t_g, t_e, max_dt)
    if len(ig) < 3:
        raise ValueError("fewer than 3 associated poses")
    Tg = to_mat(p_g[ig], q_g[ig])
    Te = to_mat(p_e[ie], q_e[ie])
    R, t = umeyama(Te[:, :3, 3], Tg[:, :3, 3])
    aligned = (R @ Te[:, :3, 3].T).T + t
    # The GT orientation is not expressed in the camera frame: estimate the constant
    # body-frame rotation X with R_gt ~ R_align R_est X (chordal mean), then express the
    # aligned estimate as full poses so that relative errors are frame-consistent.
    M = sum(Te[k, :3, :3].T @ R.T @ Tg[k, :3, :3] for k in range(len(Tg)))
    U, _, Vt = np.linalg.svd(M)
    X = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    Te = Te.copy()
    Te[:, :3, :3] = np.einsum("ij,njk,kl->nil", R, Te[:, :3, :3], X)
    Te[:, :3, 3] = aligned
    ate = float(np.sqrt(np.mean(np.sum((aligned - Tg[:, :3, 3]) ** 2, 1))))

    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Tg[:, :3, 3], axis=0), axis=1))])
    t_err, r_err = [], []
    for frac in (0.1, 0.2, 0.3, 0.4, 0.5):
        d = frac * dist[-1]
        for i in range(len(dist)):
            j = np.searchsorted(dist, dist[i] + d)
            if j >= len(dist):
                break
            dg = np.linalg.inv(Tg[i]) @ Tg[j]
            de = np.linalg.inv(Te[i]) @ Te[j]
            E = np.linalg.inv(dg) @ de
            seg = dist[j] - dist[i]
            t_err.append(np.linalg.norm(E[:3, 3]) / seg * 100.0)
            ang = np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1)))
            r_err.append(ang / seg)
    rpe_t = float(np.sqrt(np.mean(np.square(t_err)))) if t_err else float("nan")
    rpe_r = float(np.sqrt(np.mean(np.square(r_err)))) if r_err else float("nan")
    return {"pairs": len(ig), "gt_poses": len(t_g), "est_poses": len(t_e),
            "gt_length_m": float(dist[-1]), "ate_rmse_m": ate,
            "rpe_t_pct": rpe_t, "rpe_r_deg_per_m": rpe_r}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gt")
    ap.add_argument("est")
    ap.add_argument("--max-dt", type=float, default=0.02)
    args = ap.parse_args()
    try:
        res = evaluate(args.gt, args.est, args.max_dt)
    except (OSError, ValueError) as err:
        print(f"[eval] ERROR: {err}")
        return 1
    print("[eval] associated %(pairs)d/%(gt_poses)d GT poses (%(est_poses)d estimates), "
          "GT length %(gt_length_m).1f m" % res)
    print("[eval] ATE RMSE (SE3-aligned) = %(ate_rmse_m).3f m; RPE t = %(rpe_t_pct).2f %%, "
          "RPE R = %(rpe_r_deg_per_m).3f deg/m" % res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
