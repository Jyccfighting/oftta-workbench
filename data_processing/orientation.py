"""UCI-HAR session orientation calibration and controlled rotation benchmark."""

import math

import torch
from torch.utils.data import DataLoader, Subset


UCI_STANDING_LABEL = 4


def gravity_direction(windows):
    """Estimate gravity from instructed standing windows in UCI-HAR channel order."""
    gravity = (windows[..., 6:9].double() - windows[..., :3].double()).mean(dim=-2)
    direction = gravity.reshape(-1, 3).median(dim=0).values
    if not direction.isfinite().all() or direction.norm() < 1e-8:
        raise ValueError("The standing calibration windows do not give a usable gravity direction.")
    return direction / direction.norm()


def perpendicular_axis(direction):
    coordinate = torch.eye(3, dtype=direction.dtype, device=direction.device)[direction.abs().argmin()]
    axis = torch.linalg.cross(direction, coordinate)
    return axis / axis.norm()


def rodrigues(axis, sine, cosine):
    x, y, z = axis.unbind()
    zero = axis.new_zeros(())
    cross = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).view(3, 3)
    identity = torch.eye(3, dtype=axis.dtype, device=axis.device)
    return identity + sine * cross + (1 - cosine) * (cross @ cross)


def align_gravity(observed, reference):
    """Shortest proper rotation mapping the observed unit gravity to reference."""
    cross = torch.linalg.cross(observed, reference)
    sine = cross.norm()
    cosine = (observed @ reference).clamp(-1, 1)
    if sine < 1e-8:
        return rodrigues(perpendicular_axis(observed), 0.0, 1.0 if cosine >= 0 else -1.0)
    return rodrigues(cross / sine, sine, cosine)


def rotate_uci_windows(windows, rotation):
    """Apply a common 3-D rotation to body acceleration, gyroscope and total acceleration."""
    if windows.size(-1) != 9:
        raise ValueError("Orientation correction expects 9 UCI-HAR channels.")
    rotated = windows.reshape(*windows.shape[:-1], 3, 3) @ rotation.to(windows).T
    return rotated.reshape_as(windows)


def standing_calibration_indices(labels, count):
    standing = torch.as_tensor(labels).flatten() == UCI_STANDING_LABEL
    if 0 < count <= standing.numel():
        starts = torch.where(standing.unfold(0, count, 1).all(dim=1))[0]
        if starts.numel():
            return int(starts[0])
    raise ValueError(f"No consecutive UCI-HAR standing calibration segment with {count} windows.")


def setup_orientation_evaluation(args, source_loader, target_loader):
    """Hold out a prompted standing segment, then evaluate only the remaining windows."""
    source = source_loader.dataset
    target = target_loader.dataset
    count = args.orientation_calibration_windows
    start = standing_calibration_indices(target.labels, count)
    stop = start + count
    # UCI-HAR uses 50% overlap. Adjacent windows share readings with calibration.
    first, after = max(0, start - 1), min(len(target), stop + 1)
    test_indices = list(range(first)) + list(range(after, len(target)))
    if not test_indices:
        raise ValueError("The orientation calibration segment leaves no test windows.")

    calibration = torch.stack([torch.as_tensor(target[index][0]) for index in range(start, stop)])
    source_indices = torch.where(torch.as_tensor(source.labels).flatten() == UCI_STANDING_LABEL)[0]
    if not source_indices.numel():
        raise ValueError("The source domains have no standing reference windows.")
    source_windows = torch.stack([torch.as_tensor(source[int(index)][0]) for index in source_indices])
    reference = gravity_direction(source_windows)
    original = gravity_direction(calibration)
    axis = original if args.orientation_axis == "yaw" else perpendicular_axis(original)
    angle = math.radians(args.orientation_degrees)
    injected = rodrigues(axis, math.sin(angle), math.cos(angle))

    mode = args.orientation_correction
    transform = injected
    if mode == "estimated":
        observed = gravity_direction(rotate_uci_windows(calibration, injected))
        transform = align_gravity(observed, reference) @ injected
    elif mode == "oracle":
        transform = injected.T @ injected

    residual = ((transform.trace() - 1) / 2).clamp(-1, 1)
    metadata = {
        "mode": mode,
        "injected_degrees": args.orientation_degrees,
        "axis": args.orientation_axis,
        "calibration_start": start,
        "calibration_windows": count,
        "excluded_adjacent_windows": after - first - count,
        "test_windows": len(test_indices),
        "residual_rotation_degrees": math.degrees(torch.acos(residual).item()),
    }
    loader = DataLoader(Subset(target, test_indices), batch_size=target_loader.batch_size, shuffle=False)
    return loader, transform, metadata
