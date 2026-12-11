"""Unlabeled stream statistics and sample selection for OFTTA."""

import torch
import torch.nn.functional as F


def target_stat_weight(windows, valid, shrinkage, use_correlation=True):
    """Shrink target statistics using the lag-one correlation of window summaries."""
    count = valid.sum().to(windows.dtype)
    if not use_correlation:
        return count / (count + shrinkage)

    # OFTTA backbones take [batch, 1, time, sensors].
    summaries = windows.mean(dim=(1, 2))
    valid_float = valid[:, None].to(summaries.dtype)
    center = (summaries * valid_float).sum(dim=0) / count.clamp_min(1)
    centered = (summaries - center) * valid_float
    scale = (centered.square().sum(dim=0) / count.clamp_min(1)).sqrt()
    centered = centered / scale.clamp_min(1e-6)

    adjacent = (valid[:-1] & valid[1:])[:, None]
    left = centered[:-1] * adjacent
    right = centered[1:] * adjacent
    denominator = (left.square().sum() * right.square().sum()).sqrt()
    rho = (left * right).sum() / denominator.clamp_min(1e-6)
    rho = torch.where(adjacent.sum() >= 2, rho.clamp(0, 0.95), 0.0)
    effective = (count * (1 - rho) / (1 + rho)).clamp_min(1)
    effective = torch.minimum(effective, count)
    return effective / (effective + shrinkage)


def repair_sensor_windows(windows, flat_channel_fraction, spike_threshold):
    """Replace invalid readings and identify windows unsuitable for adaptation."""
    finite = windows.isfinite()
    safe = torch.where(finite, windows, 0.0)
    flat = (safe.amax(dim=2) - safe.amin(dim=2)) <= 1e-6
    flat_window = flat.float().mean(dim=(1, 2)) >= flat_channel_fraction

    median = safe.median(dim=2, keepdim=True).values
    deviation = (safe - median).abs()
    scale = (1.4826 * deviation.median(dim=2, keepdim=True).values).clamp_min(0.05)
    middle = safe[:, :, 1:-1, :]
    left = middle - safe[:, :, :-2, :]
    right = middle - safe[:, :, 2:, :]
    isolated = (left * right > 0) & (torch.minimum(left.abs(), right.abs()) > spike_threshold * scale)
    spikes = F.pad(isolated & (deviation[:, :, 1:-1, :] > spike_threshold * scale), (0, 0, 1, 1))

    repaired = torch.where(~finite | spikes, median, safe)
    failed_channels = flat[:, :, None, :] & flat_window[:, None, None, None]
    repaired = torch.where(failed_channels, 0.0, repaired)
    flagged = flat_window | (~finite | spikes).flatten(start_dim=1).any(dim=1)
    return repaired, flagged


def distinct_supports(features, classes, entropies, n_classes, limit, similarity):
    """Prioritize lower entropy and suppress near duplicates within each class."""
    retained = []
    for class_id in range(n_classes):
        indices = torch.where(classes == class_id)[0]
        indices = indices[entropies[indices].argsort(stable=True)]
        vectors = F.normalize(features[indices], dim=1)
        earlier_match = ((vectors @ vectors.T) >= similarity).tril(diagonal=-1)
        distinct = indices[~earlier_match.any(dim=1)]
        retained.append(distinct if limit == -1 else distinct[:limit])
    return torch.cat(retained)


def prototype_history_weight(features, labels, support_batches, current_batch):
    """Use distinct earlier batches and agreement between older and newer supports."""
    n_classes = labels.size(1)
    if features.size(0) == 0:
        return features.new_zeros(n_classes)

    previous = (support_batches >= 0) & (support_batches < current_batch)
    classes = labels.argmax(dim=1)
    batch_class_pairs = torch.unique(support_batches[previous] * n_classes + classes[previous])
    batch_counts = features.new_zeros(n_classes)
    batch_counts.index_add_(0, batch_class_pairs.remainder(n_classes), torch.ones_like(
        batch_class_pairs, dtype=features.dtype
    ))

    historical = labels.bool() & previous[:, None]
    batch_ids = support_batches[:, None]
    earliest = torch.where(historical, batch_ids, current_batch).amin(dim=0)
    latest = torch.where(historical, batch_ids, -1).amax(dim=0)
    midpoint = (earliest + latest) // 2
    older = historical & (batch_ids <= midpoint)
    newer = historical & (batch_ids > midpoint)
    vectors = F.normalize(features, dim=1).T
    old_center = F.normalize(vectors @ older.to(features.dtype), dim=0)
    new_center = F.normalize(vectors @ newer.to(features.dtype), dim=0)
    stability = ((old_center * new_center).sum(dim=0) - 0.90).clamp(0, 0.10) / 0.10
    extra_batches = (batch_counts - 1).clamp_min(0)
    return stability * extra_batches / (extra_batches + 2)
