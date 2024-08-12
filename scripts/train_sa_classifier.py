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
from nm_bullet.classify.classifier import bullet_dict, BulletSADataset, SAClassifier


def main(env, datadir, traindataset, testdataset, modeldir, storedatasetdir, logdir, hiddenunits, hiddenlayers,
         dropout, batchsize, target_loss, learn_rate, seed, deviceno):
    if env in bullet_dict:
        state_dim, action_dim = bullet_dict[env]['state_dim'], bullet_dict[env]['action_dim']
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

    logging.basicConfig(filename=logdir + "/train_sa_classifier_" + env + "_" + datetime_str + ".log",
                        format='%(asctime)s %(message)s',
                        filemode='w')

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    today_str = datetime.now().strftime("%d-%m-%Y")
    Path(os.path.join(modeldir, today_str)).mkdir(parents=True, exist_ok=True)

    if datadir is None:

        logger.info("Loading train dataset...")
        train_dataset = torch.load(traindataset)
        train_dataloader = DataLoader(train_dataset, batch_size=batchsize, shuffle=True)
        logger.info("Completed loading of train dataset...")

        logger.info("Loading test dataset...")
        test_dataset = torch.load(testdataset)
        test_dataloader = DataLoader(test_dataset, batch_size=batchsize, shuffle=True)
        logger.info("Completed loading of test dataset...")

    else:

        Path(storedatasetdir).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(storedatasetdir, today_str)).mkdir(parents=True, exist_ok=True)

        logger.info("Loading train dataset...")
        train_dataset = BulletSADataset(root=datadir,
                                        bullet_domain=env,
                                        train=True)
        train_dataloader = DataLoader(train_dataset, batch_size=batchsize, shuffle=True)
        logger.info("Completed loading of train dataset...")

        torch.save(train_dataset,
                   os.path.join(storedatasetdir, today_str, env + '_train_sa_dataset.pt'),
                   pickle_protocol=4)

        logger.info("Loading test dataset...")
        test_dataset = BulletSADataset(root=datadir,
                                       bullet_domain=env,
                                       train=False)
        test_dataloader = DataLoader(test_dataset, batch_size=batchsize, shuffle=True)
        logger.info("Completed loading of test dataset...")

        torch.save(test_dataset,
                   os.path.join(storedatasetdir, today_str, env + '_test_sa_dataset.pt'),
                   pickle_protocol=4)

    if (hiddenunits is None) or (hiddenlayers is None):
        hidden_arch = None
    else:
        hidden_arch = []
        for i in range(hiddenlayers):
            hidden_arch.append(hiddenunits)

    net = SAClassifier(state_dim=state_dim, action_dim=action_dim, hidden_arch=hidden_arch,
                       dropout=dropout).to(utils.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learn_rate)  # , momentum=0.9)

    logger.info("Training classifier, lr = " + str(learn_rate))

    epoch = 0
    ave_valid_loss = float('Inf')

    logger.info("Length of train dataset = " + str(len(train_dataloader)))
    # for epoch in range(num_epochs):  # loop over the dataset multiple times
    while ave_valid_loss > target_loss:
        net.train()
        running_loss, running_loss_train = 0.0, 0.0
        for i, data in enumerate(train_dataloader, 0):

            s_train, a_train, y_train = data
            s_train = s_train.type(torch.float).to(utils.device)
            a_train = a_train.type(torch.float).to(utils.device)
            y_train = y_train[:, None].type(torch.float).to(utils.device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(s_train, a_train)
            loss = net.loss(outputs, y_train)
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

            s_valid, a_valid, y_valid = valid_data
            s_valid = s_valid.type(torch.float).to(utils.device)
            a_valid = a_valid.type(torch.float).to(utils.device)
            y_valid = y_valid[:, None].type(torch.float).to(utils.device)

            valid_outputs = net(s_valid, a_valid)
            valid_loss = net.loss(valid_outputs, y_valid)

            running_valid_loss += valid_loss.item()

        ave_valid_loss = running_valid_loss / len(test_dataloader)

        logger.info('[%d] Validation loss: %.4f' % (epoch + 1, ave_valid_loss))
        epoch += 1

        if (hiddenunits is not None) and (hiddenlayers is not None):
            torch.save(net.state_dict(),
                       os.path.join(modeldir, today_str, env + '_SA_'
                                    + str(hiddenunits) + '_' + str(hiddenlayers) + '_' + str(batchsize)
                                    + '_' + str(epoch) + '.pt'),
                       pickle_protocol=4)
        else:
            torch.save(net.state_dict(),
                       os.path.join(modeldir, today_str, env + '_SA_' + str(batchsize)
                                    + '_' + str(epoch) + '.pt'),
                       pickle_protocol=4)

    logger.info("Completed training of classifier...")

    if (hiddenunits is not None) and (hiddenlayers is not None):
        torch.save(net.state_dict(),
                   os.path.join(modeldir, today_str, env + '_SA_'
                                + str(hiddenunits) + '_' + str(hiddenlayers) + '_' + str(batchsize) + '.pt'),
                   pickle_protocol=4)
    else:
        torch.save(net.state_dict(),
                   os.path.join(modeldir, today_str, env + '_SA_' + str(batchsize) + '.pt'),
                   pickle_protocol=4)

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
        for s_test, a_test, y_test in test_dataloader:

            s_test = s_test.type(torch.float).to(utils.device)
            a_test = a_test.type(torch.float).to(utils.device)
            y_test = y_test[:, None].type(torch.float).to(utils.device)

            test_outputs = net(s_test, a_test)

            test_loss += net.loss(test_outputs, y_test).item()
            y = y_test.bool()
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
    parser.add_argument('-hiddenunits', type=int, default=32,
                        help='Number of hidden units (default: 32)'
                        )
    parser.add_argument('-hiddenlayers', type=int, default=2,
                        help='Number of hidden layers (default: 2)'
                        )
    parser.add_argument('-dropout', type=float, default=0.2,
                        help='Dropout of Stacked GRU (default: 0.2)'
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
    parser.add_argument('-seed', type=int, default=999,
                        help='Random seed to be used (default: 999)'
                        )
    parser.add_argument('-deviceno', type=int, default=0,
                        help='GPU device number to use (default: 0)'
                        )
    args = parser.parse_args()

    main(args.env, args.datadir, args.traindataset, args.testdataset, args.modeldir, args.storedatasetdir,
         args.logdir, args.hiddenunits, args.hiddenlayers, args.dropout, args.batchsize, args.targetloss,
         args.learn_rate, args.seed, args.deviceno)
