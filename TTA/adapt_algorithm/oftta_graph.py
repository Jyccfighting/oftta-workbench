"""Bounded, causal nearest-neighbor inference on OFTTA features."""

import torch


def cross_batch_neighbors(scores, batches, count, min_similarity):
    """Choose up to one neighbor per batch for every row of cosine scores."""
    groups, membership = torch.unique_consecutive(batches, return_inverse=True)
    membership = membership.expand(scores.size(0), -1)
    maxima = scores.new_full((scores.size(0), groups.numel()), -torch.inf)
    maxima.scatter_reduce_(1, membership, scores, reduce="amax")

    indices = torch.arange(scores.size(1), device=scores.device).expand_as(scores)
    positions = torch.where(scores == maxima.gather(1, membership), indices, scores.size(1))
    winners = indices.new_full(maxima.shape, scores.size(1))
    winners.scatter_reduce_(1, membership, positions, reduce="amin")

    best, selected = maxima.topk(min(count, groups.numel()), dim=1)
    weights = torch.where(best >= min_similarity, ((best - 1) / 0.10).exp(), 0.0)
    return winners.gather(1, selected), weights


class CrossBatchGraph:
    def __init__(self, capacity, neighbors, min_similarity, steps, mix, temperature):
        self.capacity = capacity
        self.neighbors = neighbors
        self.min_similarity = min_similarity
        self.steps = steps
        self.mix = mix
        self.temperature = temperature
        self.reset()

    def reset(self):
        self.features = self.probabilities = self.batches = None

    def remember(self, features, probabilities, batches, trusted):
        indices = torch.where(trusted)[0]
        if not indices.numel():
            return
        # Save an even sample of a large batch so several batches can share the cache.
        quota = min(indices.numel(), max(1, self.capacity // 4))
        positions = torch.arange(quota, device=indices.device) * indices.numel() // quota
        selected = indices[positions]
        features, probabilities, batches = features[selected], probabilities[selected], batches[selected]
        if self.features is not None:
            features = torch.cat((self.features, features))
            probabilities = torch.cat((self.probabilities, probabilities))
            batches = torch.cat((self.batches, batches))
        self.features = features[-self.capacity:].clone()
        self.probabilities = probabilities[-self.capacity:].clone()
        self.batches = batches[-self.capacity:].clone()

    @torch.no_grad()
    def predict(self, features, prototype_scores, batch_index, trusted, mode):
        norms = features.norm(dim=1, keepdim=True).clamp_min(1e-12)
        vectors = features / norms
        initial = (self.temperature * prototype_scores / norms).softmax(dim=1)
        batches = torch.full((features.size(0),), batch_index, dtype=torch.long, device=features.device)
        if trusted is None:
            trusted = torch.ones_like(batches, dtype=torch.bool)

        output = initial
        if self.features is not None:
            self.features = self.features.to(vectors)
            self.probabilities = self.probabilities.to(initial)
            self.batches = self.batches.to(batches.device)
            if mode == "knn":
                scores = (vectors @ self.features.T).masked_fill(self.batches == batch_index, -torch.inf)
                indices, weights = cross_batch_neighbors(
                    scores, self.batches, self.neighbors, self.min_similarity
                )
                output = self.propagate(initial, self.probabilities, indices, weights)
            else:
                nodes = torch.cat((self.features, vectors))
                node_batches = torch.cat((self.batches, batches))
                node_trusted = torch.cat((torch.ones_like(self.batches, dtype=torch.bool), trusted))
                edges = (node_batches[:, None] != node_batches) & node_trusted
                scores = (nodes @ nodes.T).masked_fill(~edges, -torch.inf)
                indices, weights = cross_batch_neighbors(
                    scores, node_batches, self.neighbors, self.min_similarity
                )
                anchors = torch.cat((self.probabilities, initial))
                state = anchors
                for _ in range(self.steps):
                    state = self.propagate(anchors, state, indices, weights)
                output = state[-features.size(0):]

        # Subsequent batches start from the original predictions, not propagated labels.
        self.remember(vectors, initial, batches, trusted)
        return output

    def propagate(self, anchors, neighbor_probs, indices, weights):
        mass = weights.sum(dim=1, keepdim=True)
        scores = (neighbor_probs[indices] * weights[..., None]).sum(dim=1)
        blended = anchors.lerp(scores / mass.clamp_min(1e-12), self.mix)
        return torch.where(mass > 0, blended, anchors)
