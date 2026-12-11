import argparse
from datetime import datetime
import json
import os
import os.path as osp

import torch
import yaml

from data_processing.orientation import setup_orientation_evaluation
from evaluation import evaluate
from utils import get_dataset, get_model
from TTA.setup import get_adaptation


def main():

    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # print(type(DEVICE))
    parser = argparse.ArgumentParser(description='argument setting of network')
    #---------------------------------- dataset_data -----------------------------------------#
    parser.add_argument('--dataset', type=str, default='uci', help='name of feature dimension')
    parser.add_argument('--n_feature', type=int, default=9, help='name of feature dimension')
    parser.add_argument('--len_sw', type=int, default=64, help='length of sliding window')
    parser.add_argument('--n_class', type=int, default=6, help='number of class')


    #---------------------------------- dataset_domain ---------------------------------------#
    parser.add_argument('--target_domain', type=str, default='0', help='the target domain, [0 to 4]')
    parser.add_argument('-n_domains', type=int, default=5, help='number of total domains actually')
    parser.add_argument('-n_target_domains', type=int, default=1, help='number of target domains')


    #------------------------------------ adapt -------------------------------------------#
    parser.add_argument('--batch_size', type=int, default=128, help='batch size of training')
    parser.add_argument('--seed', type=int, default=10, help='seed')
    parser.add_argument('--adapt', type=bool, default=True, help='adapt or not')
    parser.add_argument('--adaption', type=str, default='source', help='adaption name')
    parser.add_argument('--out_path', type=str, default='./logs', help='log path')
    parser.add_argument('--save_model', type=bool, default=False, help='save model or not')

    #-------------------------------------- model -------------------------------------------#
    parser.add_argument('--model', type=str, default='cnn', help='choose backbone')
    parser.add_argument('--res', type=bool, default=False, help='CNN resnet or not')
    parser.add_argument('--resume', type=str, default='./ckpt', help='load the pretrain model')

    #---------------------------------- optimizer -------------------------------------------#
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate',)
    parser.add_argument('--wd', type=float, default=5e-4, help='weight delay')
    parser.add_argument('--lr_decrease_rate', type=float, default=0.5, help='ratio multiplied to initial lr')
    parser.add_argument('--lr_decrease_interval', type=int, default=20, help='lr decrease interval')

    #---------------------------------- other config ----------------------------------------#
    parser.add_argument('--dataset_cfg', type=str, default=None, help='dataset cfg')
    parser.add_argument('--algorithm_cfg', type=str, default=None, help='dataset cfg')
    parser.add_argument('--measure-latency', action='store_true', help='measure synchronized model forward latency')

    # Optional additions to OFTTA and a repeatable sensor-fault evaluation.
    parser.add_argument('--temporal-stats', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--temporal-correlation', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--stat-shrinkage', type=float, default=8.0)
    parser.add_argument('--prototype-guard', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--prototype-dedup', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--prototype-margin', type=float, default=0.05)
    parser.add_argument('--prototype-similarity', type=float, default=0.98)
    readout_modes = ('legacy', 'frozen', 'prototype', 'fixed', 'evidence', 'knn', 'graph')
    parser.add_argument('--prototype-readout', choices=readout_modes, default='legacy',
                        help='compare alternative prediction heads with OFTTA support updates')
    parser.add_argument('--readout-temperature', type=float, default=10.0,
                        help='scale the prototype cosine scores before softmax')
    parser.add_argument('--readout-mix', type=float, default=0.5,
                        help='prototype probability weight for fixed fusion')
    parser.add_argument('--graph-memory', type=int, default=128)
    parser.add_argument('--graph-neighbors', type=int, default=5)
    parser.add_argument('--graph-min-similarity', type=float, default=0.8)
    parser.add_argument('--graph-steps', type=int, default=3)
    parser.add_argument('--graph-mix', type=float, default=0.35)
    parser.add_argument('--fault-guard', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fault-repair', action=argparse.BooleanOptionalAction, default=False,
                        help='repair anomalous values while still allowing adaptation on repaired windows')
    parser.add_argument('--flat-channel-fraction', type=float, default=0.20)
    parser.add_argument('--spike-threshold', type=float, default=30.0)
    parser.add_argument('--stream-fault', choices=('none', 'dropout', 'stuck', 'spike'), default='none')
    parser.add_argument('--fault-channel-fraction', type=float, default=0.25)
    orientation_modes = ('off', 'none', 'estimated', 'oracle')
    parser.add_argument('--orientation-correction', choices=orientation_modes, default='off')
    parser.add_argument('--orientation-degrees', type=float, default=0.0)
    parser.add_argument('--orientation-axis', choices=('tilt', 'yaw'), default='tilt')
    parser.add_argument('--orientation-calibration-windows', type=int, default=8)

    args = parser.parse_args()
    # load additional config file
    if args.dataset_cfg is not None: 
        with open(args.dataset_cfg, 'r') as f:
            new_cfg = yaml.full_load(f)
        parser.set_defaults(**new_cfg)
        args = parser.parse_args()

    if args.algorithm_cfg is not None: 
        with open(args.algorithm_cfg, 'r') as f:
            new_cfg = yaml.full_load(f)
        parser.set_defaults(**new_cfg)
        args = parser.parse_args()

    stream_options = (
        args.temporal_stats or args.prototype_guard or args.fault_guard or args.fault_repair
        or args.prototype_readout != 'legacy'
    )
    if stream_options and args.adaption != 'oftta':
        parser.error('OFTTA stream options require --adaption oftta or an OFTTA algorithm config.')
    if args.prototype_readout not in readout_modes:
        parser.error('Invalid prototype readout in the algorithm configuration.')
    if args.prototype_readout in ('fixed', 'evidence', 'knn', 'graph') and not 0 < args.readout_temperature < float('inf'):
        parser.error('--readout-temperature requires a finite positive value.')
    if args.prototype_readout == 'fixed' and not 0 <= args.readout_mix <= 1:
        parser.error('--readout-mix must be in [0, 1].')
    if args.prototype_readout in ('knn', 'graph'):
        if min(args.graph_memory, args.graph_neighbors, args.graph_steps) < 1:
            parser.error('Graph memory, neighbor count, and step count must be positive.')
        if not -1 <= args.graph_min_similarity <= 1 or not 0 <= args.graph_mix <= 1:
            parser.error('Graph similarity must be in [-1, 1] and mixing in [0, 1].')
    if args.temporal_stats and not args.stat_shrinkage > 0:
        parser.error('--stat-shrinkage requires a positive value.')
    if args.prototype_guard and (not 0 <= args.prototype_margin <= 2 or not 0 < args.prototype_similarity <= 1):
        parser.error('Prototype margin must be in [0, 2] and similarity in (0, 1].')
    if args.prototype_guard and args.filter_K != -1 and args.filter_K < 1:
        parser.error('With --prototype-guard, filter_K must be positive or -1.')
    if not 0 < args.fault_channel_fraction <= 1 or not 0 < args.flat_channel_fraction <= 1:
        parser.error('Channel fractions must be in (0, 1].')
    if not args.spike_threshold > 0:
        parser.error('--spike-threshold requires a positive value.')
    if args.orientation_correction not in orientation_modes or args.orientation_axis not in ('tilt', 'yaw'):
        parser.error('Invalid orientation correction mode or rotation axis.')
    if args.orientation_correction != 'off':
        if args.dataset != 'uci':
            parser.error('Orientation calibration uses the 9-channel UCI-HAR layout.')
        if not -180 <= args.orientation_degrees <= 180 or args.orientation_calibration_windows < 1:
            parser.error('Use a rotation angle in [-180, 180] and at least one calibration window.')
    elif args.orientation_degrees:
        parser.error('--orientation-degrees requires an active --orientation-correction mode.')

    # load the time and the output dir
    # now = datetime.now()
    current_time = datetime.now().strftime("%y%m%d_%H%M%S")
    args.out = osp.join(args.out_path , args.dataset, args.adaption,  args.target_domain, current_time)
    os.makedirs(args.out)
    with open(osp.join(args.out, 'config.yaml'), 'w') as f:
        yaml.safe_dump(args.__dict__, f, default_flow_style=False)

    # load the seed and device
    torch.manual_seed(args.seed)
    args.device = DEVICE

    # dataset
    source_loader, target_loader = get_dataset(args=args)
    rotation = orientation_metadata = None
    if args.orientation_correction != 'off':
        target_loader, rotation, orientation_metadata = setup_orientation_evaluation(
            args, source_loader, target_loader
        )

    # model
    base_model = get_model(args=args)
    base_model = base_model.cuda()


    # load weights
    file_path = osp.join(args.resume, args.dataset, args.model, args.target_domain, args.dataset +'_' + args.target_domain + '_' + 'checkpoint.pth')

    checkpoint = torch.load(file_path)
    pretrained_dict = checkpoint['model_state_dict']

    # 3. load the new state dict
    base_model.load_state_dict(pretrained_dict, strict=True)


    source_metrics = evaluate(args, base_model, target_loader, rotation)
    model = get_adaptation(args, base_model)
    adapted_metrics = evaluate(args, model, target_loader, rotation)
    record_str = '\nSource Accuracy: %f,Adapt Accuracy: %f' % (
        source_metrics['accuracy'], adapted_metrics['accuracy']
    )
    print(record_str)
    print('Source Macro-F1: %.6f, Adapt Macro-F1: %.6f' % (
        source_metrics['macro_f1'], adapted_metrics['macro_f1']
    ))

    # writing log
    with open(osp.join(args.out, 'log.txt'), 'a') as f:
        f.write(record_str)
    with open(osp.join(args.out, 'metrics.json'), 'w') as f:
        metrics = {'source': source_metrics, 'adapted': adapted_metrics}
        if orientation_metadata is not None:
            metrics['orientation'] = orientation_metadata
        json.dump(metrics, f, indent=2)
        f.write('\n')

if __name__ == '__main__':
    main()
    



