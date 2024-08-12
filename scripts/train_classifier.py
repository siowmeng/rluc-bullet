import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import nm_bullet.common.utils as utils
from nm_bullet.classify.classifier import bullet_dict, BulletDataset, TSGRU, collate


def main(env, datadir, traindataset, testdataset, modeldir, storedatasetdir, logdir, gruunits, grulayers,
         dropout, batchsize, target_loss, learn_rate, markov_cost, cvar_expt, seed, deviceno):
    if env in bullet_dict:
        feature_dim = bullet_dict[env]['state_dim'] + bullet_dict[env]['action_dim']
    else:
        print("Given env not recognized")
        sys.exit(1)

    if (datadir is not None) and ((traindataset is not None) or (testdataset is not None)):
        print("Both data directory and train/test dataset have been specified")
        sys.exit(1)
    elif (datadir is None) and ((traindataset is None) or (testdataset is None)):
        print("Either data dirtectory or train/test dataset must be specified")
        sys.exit(1)
    elif ((datadir is not None) and (storedatasetdir is None)) or ((datadir is None) and (storedatasetdir is not None)):
        print("The parameter store dataset directory has unexpected value")
        sys.exit(1)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    # os.environ['CUDA_VISIBLE_DEVICES'] = str(deviceno)

    utils.set_device(deviceno)

    # creating a new directory
    Path(modeldir).mkdir(parents=True, exist_ok=True)
    Path(logdir).mkdir(parents=True, exist_ok=True)

    datetime_str = datetime.now().strftime("%d-%m-%Y_%H%M%S")

    logging.basicConfig(filename=logdir + "/train_classifier_" + env + "_" + datetime_str + ".log",
                        format='%(asctime)s %(message)s',
                        filemode='w')

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # logger.debug("This is just a harmless debug message")
    # logger.info("This is just an information for you")
    # logger.warning("OOPS!!!Its a Warning")
    # logger.error("Have you try to divide a number by zero")
    # logger.critical("The Internet is not working....")

    today_str = datetime.now().strftime("%d-%m-%Y")
    Path(os.path.join(modeldir, today_str)).mkdir(parents=True, exist_ok=True)

    if datadir is None:

        logger.info("Loading train dataset...")
        train_dataset = torch.load(traindataset)
        train_dataloader = DataLoader(train_dataset, batch_size=batchsize,
                                      collate_fn=collate, shuffle=True)
        logger.info("Completed loading of train dataset...")

        logger.info("Loading test dataset...")
        test_dataset = torch.load(testdataset)
        test_dataloader = DataLoader(test_dataset, batch_size=batchsize,
                                     collate_fn=collate, shuffle=True)
        logger.info("Completed loading of test dataset...")

    else:

        Path(storedatasetdir).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(storedatasetdir, today_str)).mkdir(parents=True, exist_ok=True)

        logger.info("Loading train dataset...")
        train_dataset = BulletDataset(root=datadir,
                                      bullet_domain=env,
                                      train=True,
                                      markov_cost=markov_cost,
                                      cvar_expt=cvar_expt)
        train_dataloader = DataLoader(train_dataset, batch_size=batchsize,
                                      collate_fn=collate, shuffle=True)
        logger.info("Completed loading of train dataset...")

        torch.save(train_dataset,
                   os.path.join(storedatasetdir, today_str, env + '_train_dataset.pt'))

        logger.info("Loading test dataset...")
        test_dataset = BulletDataset(root=datadir,
                                     bullet_domain=env,
                                     train=False,
                                     markov_cost=markov_cost,
                                     cvar_expt=cvar_expt)
        test_dataloader = DataLoader(test_dataset, batch_size=batchsize,
                                     collate_fn=collate, shuffle=True)
        logger.info("Completed loading of test dataset...")

        torch.save(test_dataset,
                   os.path.join(storedatasetdir, today_str, env + '_test_dataset.pt'))

    net = TSGRU(feature_dim=feature_dim, nb_gru_units=gruunits,
                batch_size=batchsize, gru_layers=grulayers, dropout=dropout).to(utils.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learn_rate)  # , momentum=0.9)

    logger.info("Training classifier, lr = " + str(learn_rate))

    epoch = 0
    ave_valid_loss = float('Inf')
    # for epoch in range(num_epochs):  # loop over the dataset multiple times
    while ave_valid_loss > target_loss:
        net.train()
        running_loss, running_loss_train = 0.0, 0.0
        for i, data in enumerate(train_dataloader, 0):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels, input_lengths = data

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs, log_c_out, h_out, _ = net(inputs, input_lengths)
            loss = net.loss(outputs, labels.float().reshape(-1, 1))
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            running_loss_train += loss.item()
            if i % 10 == 9:  # print every 2000 mini-batches
                logger.info('[%d, %5d] loss: %.4f' % (epoch + 1, i + 1, running_loss / 10))
                running_loss = 0.0

        logger.info('[%d] Training loss: %.4f' % (epoch + 1, running_loss_train / len(train_dataloader)))

        net.eval()

        running_valid_loss = 0.0

        for j, valid_data in enumerate(test_dataloader, 0):
            inputs_valid, labels_valid, input_lengths_valid = valid_data
            valid_outputs, valid_log_c_out, valid_h_out, _ = net(inputs_valid, input_lengths_valid)
            valid_loss = net.loss(valid_outputs, labels_valid.float().reshape(-1, 1))

            running_valid_loss += valid_loss.item()

        ave_valid_loss = running_valid_loss / len(test_dataloader)

        logger.info('[%d] Validation loss: %.4f' % (epoch + 1, ave_valid_loss))
        epoch += 1

        torch.save(net.state_dict(),
                   os.path.join(modeldir, today_str, env + '_GRU_'
                                + str(gruunits) + '_' + str(grulayers) + '_' + str(batchsize)
                                + '_' + str(epoch) + '.pt'))

    logger.info("Completed training of classifier...")

    torch.save(net.state_dict(),
               os.path.join(modeldir, today_str, env + '_GRU_'
                            + str(gruunits) + '_' + str(grulayers) + '_' + str(batchsize) + '.pt'))

    logger.info("Testing classifier...")

    test_size = len(test_dataloader.dataset)
    num_batches = len(test_dataloader)
    test_loss, correct = 0, 0
    tp, tn, fp, fn = 0, 0, 0, 0

    # tp = {0: 0, 1: 0, 2: 0}
    # tpfp = {0: 0, 1: 0, 2: 0}
    # tpfn = {0: 0, 1: 0, 2: 0}

    net.eval()

    with torch.no_grad():
        for X, y, X_lengths in test_dataloader:
            y = y.float().reshape(-1, 1)
            test_outputs, test_log_c_out, test_h_out, _ = net(X, X_lengths)
            # print(test_outputs)
            # print(test_seq_out)
            test_loss += net.loss(test_outputs, y).item()
            y = y.bool()
            correct += ((test_outputs > 0.5) == y).sum().item()
            tp += ((test_outputs > 0.5) & y).sum().item()
            fp += ((test_outputs > 0.5) & y.logical_not()).sum().item()
            tn += ((test_outputs <= 0.5) & y.logical_not()).sum().item()
            fn += ((test_outputs <= 0.5) & y).sum().item()

    logger.info("Completed testing of classifier...")

    test_loss /= num_batches
    correct /= test_size
    logger.info(f"Test Error: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
    logger.info(f"Test Error: \n Precision: {(100 * tp / (tp + fp)):>0.1f}% \n")
    logger.info(f"Test Error: \n Recall: {(100 * tp / (tp + fn)):>0.1f}% \n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-env', type=str, required=True,
                        help='Environment name: select from [NAV3, HVAC6, RES10, RES20]')
    parser.add_argument('-datadir', type=str, default=None,
                        help='Directory where the labelled trajectory data is stored')
    parser.add_argument('-traindataset', type=str, default=None,
                        help='Train dataset file containing the labelled trajectory data')
    parser.add_argument('-testdataset', type=str, default=None,
                        help='Test dataset file containing the labelled trajectory data')
    parser.add_argument('-modeldir', type=str, default='model',
                        help='Directory to which models will be saved (default: ./model)')
    parser.add_argument('-storedatasetdir', type=str, default=None,
                        help='Directory where the train and test datasets saved (default: ./dataset)')
    parser.add_argument('-logdir', type=str, default='log',
                        help='Directory to which results will be logged (default: ./log)'
                        )
    parser.add_argument('-gruunits', type=int, default=16,
                        help='Number of GRU units (default: 16)'
                        )
    parser.add_argument('-grulayers', type=int, default=4,
                        help='Number of GRU layers (default: 4)'
                        )
    parser.add_argument('-dropout', type=float, default=0.5,
                        help='Dropout of Stacked GRU (default: 0.5)'
                        )
    parser.add_argument('-batchsize', type=int, default=128,
                        help='Batch size (default: 128)'
                        )
    # parser.add_argument('-epoch', type=int, default=10,
    #                     help='Number of training epochs (default: 10)'
    #                     )
    parser.add_argument('-targetloss', type=float, default=0.015,
                        help='Target loss to stop training (default: 0.015)'
                        )
    parser.add_argument('-lr', '--learn_rate', type=float, default=0.0003,
                        help='Classifier learning rate (default: 0.0003)'
                        )
    parser.add_argument('-markov_cost', action='store_true',
                        help='Use original Markovian cost for evaluation of trajectory safety'
                        )
    parser.add_argument('-cvar_expt', action='store_true',
                        help='Use CVaR expt (default: False)'
                        )
    parser.add_argument('-seed', type=int, default=999,
                        help='Random seed to be used (default: 999)'
                        )
    parser.add_argument('-deviceno', type=int, default=0,
                        help='GPU device number to use (default: 0)'
                        )
    args = parser.parse_args()

    main(args.env, args.datadir, args.traindataset, args.testdataset, args.modeldir, args.storedatasetdir,
         args.logdir, args.gruunits, args.grulayers, args.dropout, args.batchsize, args.targetloss,
         args.learn_rate, args.markov_cost, args.cvar_expt, args.seed, args.deviceno)
