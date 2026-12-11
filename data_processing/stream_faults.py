"""Repeatable synthetic sensor faults for windowed activity streams."""

import math

import torch


class FaultStream:
    def __init__(self, kind, length, channel_fraction, seed):
        self.kind = kind
        self.start, self.end = length // 3, 2 * length // 3
        self.channel_fraction = channel_fraction
        self.generator = torch.Generator().manual_seed(seed)
        self.channels = None

    def apply(self, image, offset):
        positions = torch.arange(offset, offset + image.size(0), device=image.device)
        phase = (positions >= self.start).long() + (positions >= self.end).long()
        if self.channels is None:
            count = math.ceil(image.size(-1) * self.channel_fraction)
            self.channels = torch.randperm(image.size(-1), generator=self.generator)[:count].to(image.device)

        rows = torch.where(phase == 1)[0]
        if rows.numel() == 0:
            return phase

        damaged = image.index_select(0, rows)
        readings = damaged.index_select(-1, self.channels)
        if self.kind == "dropout":
            readings.zero_()
        elif self.kind == "stuck":
            readings = readings[:, :, :1, :].expand_as(readings)
        elif self.kind == "spike":
            readings[:, :, readings.size(2) // 2, :] += 20 * readings.abs().amax(dim=2) + 10
        damaged.index_copy_(-1, self.channels, readings)
        image.index_copy_(0, rows, damaged)
        return phase
