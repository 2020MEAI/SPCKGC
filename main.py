import argparse
import random
import time
import pickle
import os
from h_model import *
import torch
import torch.nn as nn
from torch.autograd import Variable
import numpy as np
from preprocess import load_data
from create_batch import Corpus
from utils import save_model, batch_gat_loss
from models import SpKBGATModified, SpKBGATConvOnly



import config


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Training script for SpKBGAT and Conv models")

    # EntityRank parameter
    parser.add_argument("-d", "--d", default=0.85, type=float, help="RW parameter d")

    # Dataset and paths
    parser.add_argument("-data", "--data", default="./data/FB15k-237/", help="Data directory")
    parser.add_argument("-dataset", "--dataset", type=str, default="FB15k-237", help="data directory")
    parser.add_argument("-outfolder", "--output_folder", default="./checkpoints/nell/out/", help="Model save folder")

    # Training hyperparameters
    parser.add_argument("-lr", "--lr", type=float, default=1e-3, help="Learning rate")

    # Epochs
    parser.add_argument("-e_g", "--epochs_gat", type=int, default=3200, help="Number of GAT training epochs")
    parser.add_argument("-e_c", "--epochs_conv", type=int, default=200, help="Number of Conv training epochs")

    # Embeddings
    parser.add_argument("-pre_emb", "--pretrained_emb", type=bool, default=True, help="Use pretrained embeddings")
    parser.add_argument("-emb_size", "--embedding_size", type=int, default=50, help="Embedding size if no pretrained used")

    # GAT model params
    parser.add_argument("-b_gat", "--batch_size_gat", type=int, default=149678, help="Batch size for GAT")
    parser.add_argument("-neg_s_gat", "--valid_invalid_ratio_gat", type=int, default=2, help="Valid:Invalid triple ratio for GAT")
    parser.add_argument("-w_gat", "--weight_decay_gat", type=float, default=1e-6, help="L2 weight decay for GAT")
    parser.add_argument("-drop_GAT", "--drop_GAT", type=float, default=0.5, help="Dropout for SpGAT layer")
    parser.add_argument("-alpha", "--alpha", type=float, default=0.2, help="LeakyReLU alpha for SpGAT layer")
    parser.add_argument("-out_dim", "--entity_out_dim", type=int, nargs='+', default=[100, 200], help="Entity output embedding dims")
    parser.add_argument("-h_gat", "--nheads_GAT", type=int, nargs='+', default=[2, 2], help="Number of attention heads in SpGAT")
    parser.add_argument("-margin", "--margin", type=float, default=1, help="Margin for hinge loss")

    # Conv model params
    parser.add_argument("-b_conv", "--batch_size_conv", type=int, default=128, help="Batch size for Conv")
    parser.add_argument("-w_conv", "--weight_decay_conv", type=float, default=5e-7, help="L2 weight decay for Conv")
    parser.add_argument("-alpha_conv", "--alpha_conv", type=float, default=0.2, help="LeakyReLU alpha for Conv layer")
    parser.add_argument("-neg_s_conv", "--valid_invalid_ratio_conv", type=int, default=40, help="Valid:Invalid ratio for Conv training")
    parser.add_argument("-o", "--out_channels", type=int, default=50, help="Output channels for Conv layer")
    parser.add_argument("-drop_conv", "--drop_conv", type=float, default=0.2, help="Dropout probability for Conv layer")

    parser.add_argument("-repeat_result", "--repeat_result", type=str, default='Repeat_result',help="Directory to save the result file (e.g., mean ± std over multiple runs)")
    parser.add_argument("-repeat_times", "--repeat_times", type=int, default=10,help="Number of times to repeat training and evaluation for statistical analysis")

    return parser.parse_args()


def train_gat(args):
    """Train GAT model."""
    print("Defining GAT model...")

    print("\nModel type -> GAT layer with {} heads used , Initital Embeddings training".format(args.nheads_GAT[0]))

    model_gat = SpKBGATModified(
        entity_embeddings,
        relation_embeddings,
        args.entity_out_dim,
        args.entity_out_dim,
        args.drop_GAT,
        args.alpha,
        args.d,
        args.nheads_GAT
    )
    if CUDA:
        model_gat.cuda()

    optimizer = torch.optim.Adam(model_gat.parameters(), lr=args.lr, weight_decay=args.weight_decay_gat)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

    gat_loss_func = nn.MarginRankingLoss(margin=args.margin)


    # Initialize entity rank parameter
    entity_rank = nn.Parameter(torch.full((len(entity_embeddings),), 1 / len(entity_embeddings)))
    if CUDA:
        entity_rank = entity_rank.cuda()

    all_W_loss, all_SP_loss, all_P_loss = [], [], []

    print(f"Number of GAT epochs: {args.epochs_gat}")

    for epoch in range(args.epochs_gat):
        print(f"\nEpoch {epoch}")

        # Shuffle training triples
        rand_seed = random.randint(0, 100)
        random.seed(rand_seed)
        random.shuffle(Corpus_.train_triples)
        Corpus_.train_indices = np.array(list(Corpus_.train_triples), dtype=np.int32)

        model_gat.train()
        start_time = time.time()

        num_iters_per_epoch = (len(Corpus_.train_indices) + args.batch_size_gat - 1) // args.batch_size_gat
        print(f"Iterations per epoch: {num_iters_per_epoch}")

        W_losses, SP_losses, P_losses = [], [], []

        for iters in range(num_iters_per_epoch):
            iter_start = time.time()

            train_indices, train_values = Corpus_.get_iteration_batch(iters)

            if CUDA:
                train_indices = Variable(torch.LongTensor(train_indices)).cuda()
                train_values = Variable(torch.FloatTensor(train_values)).cuda()
            else:
                train_indices = Variable(torch.LongTensor(train_indices))
                train_values = Variable(torch.FloatTensor(train_values))

            optimizer.zero_grad()

            # Structure-Aware Representation Learning --> structural representation of entities and relations
            entity_struct_embed, relation_embed = model_gat(Corpus_, Corpus_.train_adj_matrix, train_indices, entity_rank)

            # Interaction-Aware Preference Learning
            pref_update = AFF_ResidualUpdateLayer(entity_struct_embed.shape[1])
            head_pref_embed, tail_pref_embed = pref_update(entity_struct_embed, edge_index)

            W_loss, SP_loss, P_loss = batch_gat_loss(gat_loss_func, train_indices, entity_struct_embed, relation_embed, head_pref_embed, tail_pref_embed, args.valid_invalid_ratio_gat, args.alpha)

            W_loss.backward()
            optimizer.step()

            W_losses.append(W_loss.item())
            SP_losses.append(SP_loss.item())
            P_losses.append(P_loss.item())

            print(f"Iter {iters}, time: {time.time() - iter_start:.4f}s, "
                  f"W_loss: {W_loss.item():.4f}, SP_loss: {SP_loss.item():.4f}, P_loss: {P_loss.item():.4f}, ")

        scheduler.step()

        print(f"Epoch {epoch} summary: avg_W_loss={np.mean(W_losses):.4f}, "f"avg_SP_loss={np.mean(SP_losses):.4f}, avg_P_loss={np.mean(P_losses):.4f}, "
              f"time={time.time() - start_time:.2f}s")

        all_W_loss.append(np.mean(W_losses))
        all_SP_loss.append(np.mean(SP_losses))
        all_P_loss.append(np.mean(P_losses))

        save_model(model_gat, args.data, epoch,args.output_folder, args.epochs_gat)

    return all_W_loss, all_SP_loss, all_P_loss


def train_conv(args):
    """Train convolutional model."""
    print("Defining Conv model...")

    model_gat = SpKBGATModified(
        entity_embeddings, relation_embeddings, args.entity_out_dim, args.entity_out_dim,
        args.drop_GAT, args.alpha, args.d, args.nheads_GAT
    )
    model_conv = SpKBGATConvOnly(
        entity_embeddings, relation_embeddings, args.entity_out_dim, args.entity_out_dim,
        args.drop_GAT, args.drop_conv, args.alpha, args.alpha_conv,
        args.nheads_GAT, args.out_channels
    )

    if CUDA:
        model_gat.cuda()
        model_conv.cuda()

    # Load pretrained GAT model weights for Conv initialization
    model_gat.load_state_dict(torch.load(f'{args.output_folder}/trained_{args.epochs_gat - 1}.pth'))
    model_conv.final_entity_embeddings = model_gat.final_entity_embeddings
    model_conv.final_relation_embeddings = model_gat.final_relation_embeddings

    print(f"Initialized Conv embeddings: entity {model_conv.final_entity_embeddings.shape}, "
          f"relation {model_conv.final_relation_embeddings.shape}")

    Corpus_.batch_size = args.batch_size_conv
    Corpus_.invalid_valid_ratio = args.valid_invalid_ratio_conv

    optimizer = torch.optim.Adam(model_conv.parameters(), lr=args.lr, weight_decay=args.weight_decay_conv)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5)

    margin_loss = nn.SoftMarginLoss()

    epoch_losses = []
    print(f"Number of Conv epochs: {args.epochs_conv}")

    for epoch in range(args.epochs_conv):
        print(f"\nEpoch {epoch}")

        random.shuffle(Corpus_.train_triples)
        Corpus_.train_indices = np.array(list(Corpus_.train_triples), dtype=np.int32)

        model_conv.train()
        start_time = time.time()
        epoch_loss = []

        num_iters_per_epoch = (len(Corpus_.train_indices) + args.batch_size_conv - 1) // args.batch_size_conv
        print(f"Iterations per epoch: {num_iters_per_epoch}")

        for iters in range(num_iters_per_epoch):
            iter_start = time.time()
            train_indices, train_values = Corpus_.get_iteration_batch(iters)

            if CUDA:
                train_indices = Variable(torch.LongTensor(train_indices)).cuda()
                train_values = Variable(torch.FloatTensor(train_values)).cuda()
            else:
                train_indices = Variable(torch.LongTensor(train_indices))
                train_values = Variable(torch.FloatTensor(train_values))

            preds = model_conv(Corpus_, Corpus_.train_adj_matrix, train_indices)

            optimizer.zero_grad()
            loss = margin_loss(preds.view(-1), train_values.view(-1))
            loss.backward()
            optimizer.step()

            epoch_loss.append(loss.item())

            print(f"Iter {iters}, time: {time.time() - iter_start:.4f}s, loss: {loss.item():.4f}")

        scheduler.step()

        print(f"Epoch {epoch} summary: avg_loss={np.mean(epoch_loss):.4f}, time={time.time() - start_time:.2f}s")

        epoch_losses.append(np.mean(epoch_loss))

        save_model(model_conv, args.data, epoch, args.output_folder + "conv/", args.epochs_conv)

    return epoch_losses


def evaluate_conv(args, unique_entities):
    """Evaluate convolutional model."""
    model_conv = SpKBGATConvOnly(
        entity_embeddings, relation_embeddings, args.entity_out_dim, args.entity_out_dim,
        args.drop_GAT, args.drop_conv, args.alpha, args.alpha_conv,
        args.nheads_GAT, args.out_channels
    )

    model_conv.load_state_dict(torch.load('{0}conv/trained_{1}.pth'.format(args.output_folder, args.epochs_conv - 1)))

    if CUDA:
        model_conv.cuda()

    model_conv.eval()
    with torch.no_grad():
        cumulative_mean_recip_rank, cumulative_hits_one, cumulative_hits_three, cumulative_hits_ten = Corpus_.get_validation_pred(args, model_conv, unique_entities)
    return cumulative_mean_recip_rank, cumulative_hits_one, cumulative_hits_three, cumulative_hits_ten


def save_rep():
    os.makedirs(args.repeat_result, exist_ok=True)
    output_file = os.path.join(args.repeat_result, args.dataset + '_' + str(args.repeat_times) + 'times_result.txt')
    with open(output_file, "w") as f:
        f.write("=== Individual Results ===\n")
        print("=== Individual Results ===")
        for i in range(len(MRR_list)):
            line = (f"Run {i + 1}: MRR={MRR_list[i]:.4f}, Hit@1={Hit1_list[i]:.4f}, "
                    f"Hit@3={Hit3_list[i]:.4f}, Hit@10={Hit10_list[i]:.4f}")
            f.write(line + "\n")
            print(line)

        f.write("\n=== Final Results (Mean ± Std) ===\n")
        print("\n=== Final Results (Mean ± Std) ===")
        metrics = {
            "MRR": MRR_list,
            "Hit@1": Hit1_list,
            "Hit@3": Hit3_list,
            "Hit@10": Hit10_list
        }
        for name, values in metrics.items():
            mean = np.mean(values)
            std = np.std(values)
            line = f"{name}: {mean:.4f} ± {std:.4f}"
            f.write(line + "\n")
            print(line)

def print_decorated(text, total_len=80, symbol='#'):
    side_len = (total_len - len(text)) // 2
    right_len = total_len - len(text) - side_len
    print(symbol * side_len + text + symbol * right_len)


if __name__ == "__main__":
    args = parse_args()
    print(args)

    MRR_list, Hit1_list, Hit3_list, Hit10_list = [], [], [], []
    for i in range(args.repeat_times):
        print_decorated(f"repeated experiment: {i}", total_len=90)
        # Load data
        Corpus_, entity_embeddings, relation_embeddings, edge_index = load_data(args)
        print(f"Initial entity embeddings size: {entity_embeddings.size()}, relation embeddings size: {relation_embeddings.size()}")
        CUDA = torch.cuda.is_available()
        # Train models
        all_W_loss, all_SP_loss, all_P_loss = train_gat(args)
        epoch_losses = train_conv(args)
        # Evaluate conv model
        cumulative_mean_recip_rank, cumulative_hits_one, cumulative_hits_three, cumulative_hits_ten = evaluate_conv(args, Corpus_.unique_entities_train)
        MRR_list.append(cumulative_mean_recip_rank)
        Hit1_list.append(cumulative_hits_one)
        Hit3_list.append(cumulative_hits_three)
        Hit10_list.append(cumulative_hits_ten)
        torch.cuda.empty_cache()

    save_rep()
