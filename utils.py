import torch
from models import SpKBGATModified, SpKBGATConvOnly
from layers import ConvKB
from torch.autograd import Variable
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from copy import deepcopy
from preprocess import build_data
from create_batch import Corpus

import random
import argparse
import os
import logging
import time
import pickle
from h_model import *
import os
import config
CUDA = torch.cuda.is_available()


def save_model(model, name, epoch, folder_name, total_epoch):
    torch.save(model.state_dict(),
                       (folder_name + "trained_present.pth"))
    print("Saving Present Model")
    if (epoch+1)  == total_epoch:
        print("Saving Model")
        torch.save(model.state_dict(),
                       (folder_name + "trained_{}.pth").format(epoch))
        print("Done saving Model")
    else:
        print("Model unsaved")


gat_loss_func = nn.MarginRankingLoss(margin=0.5)

def batch_gat_loss(gat_loss_func, train_indices, entity_embed, relation_embed,head_pref_embed, tail_pref_embed, valid_invalid_ratio_gat, alpha):
    len_pos_triples = int(train_indices.shape[0] / (int(valid_invalid_ratio_gat) + 1))

    pos_triples = train_indices[:len_pos_triples]
    neg_triples = train_indices[len_pos_triples:]
    pos_triples = pos_triples.repeat(int(valid_invalid_ratio_gat), 1)

    ################################ structural scores ################################
    # positive triples
    source_embeds = entity_embed[pos_triples[:, 0]]
    relation_embeds = relation_embed[pos_triples[:, 1]]
    tail_embeds = entity_embed[pos_triples[:, 2]]
    S_pos = source_embeds + relation_embeds - tail_embeds
    # negative triples
    source_embeds = entity_embed[neg_triples[:, 0]]
    relation_embeds = relation_embed[neg_triples[:, 1]]
    tail_embeds = entity_embed[neg_triples[:, 2]]
    S_neg = source_embeds + relation_embeds - tail_embeds

    ################################ preference score ################################
    # positive triples
    P_pos_source_embeds = head_pref_embed[pos_triples[:, 0]]
    P_pos_relation_embeds = relation_embed[pos_triples[:, 1]]
    P_pos_tail_embeds = tail_pref_embed[pos_triples[:, 2]]
    P_pos_x = P_pos_source_embeds + P_pos_relation_embeds - P_pos_tail_embeds
    P_pos_norm = torch.norm(P_pos_x, p=1, dim=1)
    # negative triples
    P_neg_source_embeds = head_pref_embed[neg_triples[:, 0]]
    P_neg_relation_embeds = relation_embed[neg_triples[:, 1]]
    P_neg_tail_embeds = tail_pref_embed[neg_triples[:, 2]]
    P_neg_x = P_neg_source_embeds + P_neg_relation_embeds - P_neg_tail_embeds
    P_neg_norm = torch.norm(P_neg_x, p=1, dim=1)

    ################################ structure-preference score ################################
    # positive triples
    SP_pos_x = S_pos * torch.tanh(P_pos_x)
    SP_pos_norm = torch.norm(SP_pos_x, p=1, dim=1)
    # negative triples
    SP_neg_x = S_neg * torch.tanh(P_neg_x)
    SP_neg_norm = torch.norm(SP_neg_x, p=1, dim=1)

    if CUDA:
        y = -torch.ones(int(valid_invalid_ratio_gat) * len_pos_triples).cuda()
    else:
        y = -torch.ones(int(valid_invalid_ratio_gat) * len_pos_triples)


    P_loss = gat_loss_func(P_pos_norm, P_neg_norm, y)
    SP_loss = gat_loss_func(SP_pos_norm, SP_neg_norm, y)
    W_loss = alpha * SP_loss + (1-alpha) * P_loss

    return W_loss, SP_loss, P_loss





