from copy import deepcopy
import torch
import torch.nn as nn
import torch.jit
from TTA.adapt_algorithm.oftta_graph import CrossBatchGraph
from TTA.adapt_algorithm.oftta_stream import (
    distinct_supports, prototype_history_weight, repair_sensor_windows, target_stat_weight
)


def find_bns(model, priors):
    replace_mods = []
    queue = [(model, '')]
    index = 0
    while queue:
        parent, name = queue.pop(0)
        for child_name, child in parent.named_children():
            module_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.BatchNorm2d):
                module = Weighted_BN(child, priors[index])
                index +=1
                replace_mods.append((parent, child_name, module))
            else:
                queue.append((child, module_name))
    return replace_mods


class Weighted_BN(nn.Module):
    def __init__(self, layer, prior):
        assert prior >= 0 and prior <= 1
        super().__init__()
        self.layer = layer
        self.layer.eval()
        self.prior = prior
        self.register_buffer("running_mean", layer.running_mean.detach().clone(), persistent=False)
        self.register_buffer("running_std", torch.sqrt(layer.running_var.detach()) + 1e-5, persistent=False)
        self.target_indices = None
        self.target_scale = None

    def forward(self, input):
        if self.target_indices is not None and self.target_indices.numel() == 0:
            weighted_mean, weighted_std = self.running_mean, self.running_std
        else:
            trusted = input if self.target_indices is None else input.index_select(0, self.target_indices)
            batch_mean = trusted.mean([0, 2, 3])
            batch_std = torch.sqrt(trusted.var([0, 2, 3], unbiased=False) + self.layer.eps)
            source_weight, target_weight = self.prior, 1 - self.prior
            if self.target_scale is not None:
                target_weight = target_weight * self.target_scale
                source_weight = 1 - target_weight
            weighted_mean = source_weight * self.running_mean + target_weight * batch_mean.detach()
            weighted_std = source_weight * self.running_std + target_weight * batch_std.detach()
        
        input = (input - weighted_mean[None,:,None,None]) / weighted_std[None,:,None,None]



        return input * self.layer.weight[None,:,None,None] + self.layer.bias[None,:,None,None]



class OFTTA(nn.Module):
    """
    """
    def __init__(self, args, model, optimizer, steps=1, episodic=False):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.args = args
        assert steps > 0, "tent requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        self.temporal_stats = getattr(args, "temporal_stats", False)
        self.prototype_guard = getattr(args, "prototype_guard", False)
        self.fault_guard = getattr(args, "fault_guard", False)
        self.fault_repair = self.fault_guard or getattr(args, "fault_repair", False)
        self.prototype_readout = getattr(args, "prototype_readout", "legacy")
        self.graph = None
        if self.prototype_readout in ("knn", "graph"):
            self.graph = CrossBatchGraph(
                args.graph_memory, args.graph_neighbors, args.graph_min_similarity,
                args.graph_steps, args.graph_mix, args.readout_temperature
            )

        

        priors = get_priors(args)
        # replace BN in the model
        replace_mods = find_bns(self.model, priors)
        for (parent, name, child) in replace_mods:
            setattr(parent, name, child)
        self.norms = tuple(child for _, _, child in replace_mods)




        self.classifier = get_classifier(self.args, self.model)
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)


        self.num_classes = get_num_classes(args)

        self.warmup_supports = self.classifier.weight.data 
        warmup_prob = self.classifier(self.warmup_supports) 
        self.warmup_ent = softmax_entropy(warmup_prob)
        self.warmup_labels = torch.nn.functional.one_hot(warmup_prob.argmax(1), num_classes=self.num_classes).float()


        self.reset_supports()

        self.filter_K = args.filter_K
        self.softmax = torch.nn.Softmax(-1)

        self.flag = 1



    def forward(self, x):
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            outputs = forward_and_adapt(self, x, self.model, self.classifier, self.optimizer)

        self.batch_index += 1
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)
        self.reset_supports()

    def reset_supports(self):
        # Guarded admission starts from source predictions until classes have trusted examples.
        initial = slice(0) if self.prototype_guard else slice(None)
        self.supports = self.warmup_supports[initial].detach()
        self.labels = self.warmup_labels[initial].detach()
        self.ent = self.warmup_ent[initial].detach()
        self.batch_index = 0
        self.support_batches = None
        if self.prototype_readout == "evidence":
            self.support_batches = self.labels.new_full((len(self.labels),), -1, dtype=torch.long)
        self.last_fault_mask = None
        self.last_admission = None
        self.last_readout = None
        if self.graph is not None:
            self.graph.reset()

    def stream_features(self, x, model):
        if not (self.fault_repair or self.temporal_stats):
            return model(x), None

        valid = None
        if self.fault_repair:
            x, self.last_fault_mask = repair_sensor_windows(
                x, self.args.flat_channel_fraction, self.args.spike_threshold
            )
            if self.fault_guard:
                valid = ~self.last_fault_mask

        indices = None
        if valid is not None:
            indices = torch.where(valid)[0]
            if indices.numel() == x.size(0):
                indices = None

        scale = None
        if self.temporal_stats:
            trusted = valid if valid is not None else torch.ones(x.size(0), dtype=torch.bool, device=x.device)
            scale = target_stat_weight(
                x, trusted, self.args.stat_shrinkage, self.args.temporal_correlation
            )

        for norm in self.norms:
            norm.target_indices, norm.target_scale = indices, scale
        try:
            return model(x), valid
        finally:
            for norm in self.norms:
                norm.target_indices = norm.target_scale = None

    def prototypes(self):
        weights = nn.functional.normalize(self.supports, dim=1).T @ self.labels
        return nn.functional.normalize(weights, dim=0)

    def retain_supports(self, indices):
        self.supports = self.supports[indices]
        self.labels = self.labels[indices]
        self.ent = self.ent[indices]
        if self.support_batches is not None:
            self.support_batches = self.support_batches[indices]

    def readout(self, features, frozen_logits, prototype_scores, history_weight, trusted):
        self.last_readout = (
            frozen_logits.argmax(dim=1), prototype_scores.argmax(dim=1), history_weight
        )
        if self.prototype_readout == "prototype":
            return prototype_scores
        if self.prototype_readout == "frozen":
            return frozen_logits
        if self.graph is not None:
            return self.graph.predict(
                features, prototype_scores, self.batch_index, trusted, self.prototype_readout
            )

        frozen_prob = frozen_logits.softmax(dim=1)
        cosine = prototype_scores / features.norm(dim=1, keepdim=True).clamp_min(1e-12)
        prototype_prob = (self.args.readout_temperature * cosine).softmax(dim=1)
        weight = self.args.readout_mix if self.prototype_readout == "fixed" else history_weight
        combined = (1 - weight) * frozen_prob + weight * prototype_prob
        return combined / combined.sum(dim=1, keepdim=True)



@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)



@torch.no_grad()
def forward_and_adapt(self, x, model, classifier, optimizer):
    output, valid = self.stream_features(x, model)
    trusted = valid
    if not isinstance(output, tuple):
        return output

    _, feature = output
    logits = classifier(feature)
    classes = logits.argmax(dim=1)
    entropies = softmax_entropy(logits)
    self.supports = self.supports.to(feature.device)
    self.labels = self.labels.to(feature.device)
    self.ent = self.ent.to(feature.device)

    history_weight = None
    if self.support_batches is not None:
        self.support_batches = self.support_batches.to(feature.device)
        history_weight = prototype_history_weight(
            self.supports, self.labels, self.support_batches, self.batch_index
        )

    if self.prototype_guard:
        probabilities = logits.softmax(dim=1)
        unit_features = nn.functional.normalize(feature, dim=1)
        covered = self.labels.any(dim=0)
        scores = (unit_features @ self.prototypes()).masked_fill(~covered, -1e4)
        best_scores, best_classes = scores.topk(2, dim=1)
        agrees = (classes == best_classes[:, 0]) & (
            (best_scores[:, 0] - best_scores[:, 1]) >= self.args.prototype_margin
        )
        source_scores = probabilities.topk(2, dim=1).values
        source_confident = (source_scores[:, 0] - source_scores[:, 1]) >= self.args.prototype_margin
        agrees = torch.where(covered[classes] & (covered.sum() >= 2), agrees, source_confident)
        valid = agrees if valid is None else valid & agrees
        self.last_admission = (valid, classes)

    candidates = feature
    if valid is not None:
        candidates, classes, entropies = feature[valid], classes[valid], entropies[valid]
    if candidates.size(0):
        labels = nn.functional.one_hot(classes, num_classes=self.num_classes).float()
        self.supports = torch.cat([self.supports, candidates])
        self.labels = torch.cat([self.labels, labels])
        self.ent = torch.cat([self.ent, entropies])
        if self.support_batches is not None:
            batch_ids = self.support_batches.new_full((candidates.size(0),), self.batch_index)
            self.support_batches = torch.cat([self.support_batches, batch_ids])
        if self.prototype_guard and self.args.prototype_dedup:
            indices = distinct_supports(
                self.supports, self.labels.argmax(dim=1), self.ent, self.num_classes,
                self.filter_K, self.args.prototype_similarity
            )
            self.retain_supports(indices)
        else:
            select_supports(self)

    prototypes = self.prototypes()
    if self.prototype_readout != "legacy":
        return self.readout(feature, logits, feature @ prototypes, history_weight, trusted)
    if not self.prototype_guard:
        return feature @ prototypes

    # Compare normalized prototype scores only within the covered classes. Keep
    # the source probability mass of classes that have not entered memory yet.
    covered = self.labels.any(dim=0)
    similarities = (10 * (unit_features @ prototypes)).masked_fill(~covered, -1e4)
    covered_mass = (probabilities * covered).sum(dim=1, keepdim=True)
    reassigned = torch.where(covered, similarities.softmax(dim=1) * covered_mass, probabilities)
    return (probabilities + reassigned) * 0.5


# inspired by https://github.com/matsuolab/T3A
def select_supports(self):
    if self.filter_K == -1:
        return self.supports, self.labels

    classes = self.labels.argmax(dim=1)
    retained = []
    all_indices = torch.arange(len(self.ent), device=self.ent.device)
    for class_id in range(self.num_classes):
        mask = classes == class_id
        _, order = torch.sort(self.ent[mask])
        retained.append(all_indices[mask][order[:self.filter_K]])
    self.retain_supports(torch.cat(retained))
    return self.supports, self.labels


def collect_params(model):
    """Collect the affine scale + shift parameters from batch norms.

    Walk the model's modules and collect all batch normalization parameters.
    Return the parameters and their names.

    Note: other choices of parameterization are possible!
    """
    params = []
    names = []
    for nm, m in model.named_modules():

        if isinstance(m, nn.BatchNorm2d):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:  
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names


def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model):
    """Configure model for use with tent."""
    model.eval()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            # m.requires_grad_(True)
            m.track_running_stats = False
            # m.running_mean = None
            # m.running_var = None
    return model


def get_classifier(args, model):

    return model.classifier


def get_num_classes(args):
    print(args.dataset, 'args.dataset')
    if args.dataset == "uci":
        num_classes = 6
    elif args.dataset == 'unimib':
        num_classes = 17
    elif args.dataset == 'oppo':
        num_classes = 17
    else:
        print('not this dataset')

    return num_classes

def get_priors(args):
    prior_max = 0.99
    prior_min = 0.1
    if args.dataset == "uci":
        num_prior = 6
    elif args.dataset == 'unimib':
        num_prior = 6
    elif args.dataset == 'oppo':
        num_prior = 3
    else:
        print('not this dataset')

    priors = []
    factor = (prior_max/prior_min) ** (1/(num_prior-1))
    for _ in range(num_prior):
        tmp_prior = prior_min
        prior_min = prior_min * factor
        priors.append(tmp_prior)

    return priors
