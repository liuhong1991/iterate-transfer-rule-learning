import os
import argparse
import logging
import torch
import random
import numpy as np
import math
import json

from alignments import get_embedding_similarities
from mapping import getSimilarityMatrix, getP
from embedding import main, collate_dgl, move_batch_to_device_dgl

if __name__ == '__main__':

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description='TransE model')

    # Experiment setup params
    parser.add_argument("--model", type=str, default="TranserRL", help="model name")
    parser.add_argument("--expri_name", "-e", type=str, default="default",
                        help="A folder with this name would be created to dump saved models and log files")
    parser.add_argument("--sourceDataset", "-ds", type=str, default="FB15K", help="Dataset string")
    parser.add_argument("--targetDataset", "-dt", type=str, default="aircraft", help="Dataset string")
    parser.add_argument("--gpu", type=int, default=0, help="Which GPU to use?")

    # Training regime params
    parser.add_argument("--num_epochs", "-ne", type=int, default=5, help="Learning rate of the optimizer")
    parser.add_argument("--eval_every_iter", type=int, default=455, help="Interval of iterations to evaluate the model?")
    parser.add_argument("--save_every", type=int, default=1, help="Interval of epochs to save a checkpoint of the model?")
    parser.add_argument("--early_stop", type=int, default=100, help="Early stopping patience")
    parser.add_argument("--optimizer", type=str, default="Adam", help="Which optimizer to use?")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate of the optimizer")
    parser.add_argument("--clip", type=int, default=1000,
                        help="Maximum gradient norm allowed")
    parser.add_argument("--l2", type=float, default=5e-2, help="Regularization constant for GNN weights")
    parser.add_argument("--margin", type=float, default=10,
                        help="The margin between positive and negative samples in the max-margin loss")

    # Data processing pipeline params
    parser.add_argument("--max_links", type=int, default=1000000,
                        help="Set maximum number of train links (to fit into memory)")
    parser.add_argument("--hop", type=int, default=2, help="Enclosing subgraph hop number")
    parser.add_argument("--max_nodes_per_hop", "-max_h", type=int, default=None, help="if > 0, upper bound the # nodes per hop by subsampling")
    parser.add_argument('--constrained_neg_prob', '-cn', type=float, default=0.0,
                        help='with what probability to sample constrained heads/tails while neg sampling')
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_neg_samples_per_link", '-neg', type=int, default=1, help="Number of negative examples to sample per positive link")
    parser.add_argument("--num_workers", type=int, default=16, help="Number of dataloading processes")
    parser.add_argument('--enclosing_sub_graph', '-en', type=bool, default=False, help='whether to only consider enclosing subgraph')
    # Model params
    parser.add_argument("--rel_emb_dim", "-r_dim", type=int, default=32, help="Relation embedding size")
    parser.add_argument("--num_gcn_layers", "-l", type=int, default=2, help="Number of GCN layers")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate in edges of the subgraphs")
    parser.add_argument('--target2nei_atten', action='store_true', help='apply target-aware attention for 2-hop neighbors')
    parser.add_argument('--conc', action='store_true', help='apply target-aware attention for 2-hop neighbors')
    parser.add_argument('--epoch', type=int, default=0, help='to record epoch')
    parser.add_argument('--ablation', type=int, default=0,
                        help='0,1 correspond to base, NE')

    parser.add_argument('--seed', default=41504, type=int, help='Seed for randomization')
    parser.add_argument('--load_model', default=False, type=bool, help='load graph classification model')
    parser.add_argument('--curr_model', default=None, type=str, help='running model')
    parser.add_argument('--loop_flag', default=None, type=str, help='running model')

    params = parser.parse_args()
    params.main_dir = os.path.relpath(os.path.dirname(os.path.abspath(__file__)))
    exps_dir = os.path.join(params.main_dir, 'task', 'expri_save_models')
    if not os.path.exists(exps_dir):
        os.makedirs(exps_dir)

    params.exp_dir = os.path.join(exps_dir,  params.expri_name)

    if not os.path.exists(params.exp_dir):
        os.makedirs(params.exp_dir)

    print('============ Params ============')
    print('\n'.join('%s: %s' % (k, str(v)) for k, v
                    in sorted(dict(vars(params)).items())))
    print('============================================')

    with open(os.path.join(params.exp_dir, "params.json"), 'w') as fout:
        json.dump(vars(params), fout)

    ptM = []
    psM = []
    psD = []
    ptD = []
    sPredicates = getP(params.sourceDataset, 1345)
    tPredicates = getP(params.targetDataset, 10)
    for pt in range(10):
        if os.path.exists(os.path.join('data', params.targetDataset, str(pt) + '-relation2id.txt')):
            ptM.append(getSimilarityMatrix(pt, tPredicates.get(pt), params.targetDataset))
            ptD.append(pt)
    for ps in range(1345):
        if os.path.exists(os.path.join('data', params.sourceDataset, str(ps) + '-relation2id.txt')):
            psM.append(getSimilarityMatrix(ps, sPredicates.get(ps), params.sourceDataset))
            psD.append(ps)
    alignment_matrix = get_embedding_similarities(np.array(ptM), np.array(psM), num_top=None)
    sorted_indices = np.argsort(alignment_matrix)
    targetFiles = {}
    for node_index in range(10):
        node_sorted_indices = sorted_indices[node_index]
        targetFiles.setdefault(ptD[node_index], [psD[i] for i in list(node_sorted_indices[-10:])])

    np.random.seed(params.seed)
    random.seed(params.seed)
    torch.manual_seed(params.seed)
    if torch.cuda.is_available():
        params.device = torch.device('cuda:%d' % params.gpu)
        torch.cuda.manual_seed_all(params.seed)
        torch.backends.cudnn.deterministic = True
    else:
        params.device = torch.device('cpu')

    params.collate_fn = collate_dgl
    params.move_batch_to_device = move_batch_to_device_dgl

    sps = set()
    for tp, sp in targetFiles.items():
        sps = sps.union(set(sp))

    sps = list(sps)
    tps = list(targetFiles.keys())


    for predicate in tps:
        params.files = {
            params.targetDataset: [predicate]
        }
        params.file_paths = {}
        params.file_paths.setdefault(params.targetDataset + str(predicate), []).append(
            os.path.join(params.main_dir, 'data/{}/{}'.format(params.targetDataset, str(predicate))))
        try:
            main(params)
        except:
            print('=============Unknown Error===================')
    for predicate in sps:
        params.files = {
            params.sourceDataset: [predicate]
        }
        params.file_paths = {}
        params.file_paths.setdefault(params.sourceDataset + str(predicate), []).append(
            os.path.join(params.main_dir, 'data/{}/{}'.format(params.sourceDataset, str(predicate))))
        try:
            main(params)
        except:
            print('=============Unknown Error===================')
