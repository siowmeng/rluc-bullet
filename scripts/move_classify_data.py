import argparse
import glob
import logging
import os
import pathlib
import random
import sys
from datetime import datetime

import numpy as np

from nm_bullet.safety.label import labelled_trajectory


def main(datadir, writedir, start_seed, end_seed, test_split, markov_cost, logdir):

    datetime_str = datetime.now().strftime("%d-%m-%Y_%H%M%S")

    logging.basicConfig(filename=os.path.join(logdir, "move_classify_data_" + datetime_str + ".log"),
                        format='%(asctime)s %(message)s',
                        filemode='w')

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    logger.info("Checking destination directory")

    destdir, numfiles, perc_stepsafe = {}, {}, {}
    for phase, safety_cls in ((p, s) for p in ['train', 'test'] for s in ['safe', 'unsafe']):
        destdir[(phase, safety_cls)] = os.path.join(writedir, phase, safety_cls)
        pathlib.Path(destdir[(phase, safety_cls)]).mkdir(parents=True, exist_ok=True)
        numfiles_path = os.path.join(destdir[(phase, safety_cls)], 'numfiles.txt')
        if os.path.exists(numfiles_path):
            with open(numfiles_path, 'r') as f:
                numfiles[(phase, safety_cls)] = int(f.read())
        else:
            numfiles[(phase, safety_cls)] = 0
        perc_stepsafe[(phase, safety_cls)] = []
    init_numfiles = numfiles.copy()

    # Loop over all seeds
    for i in range(start_seed, end_seed + 1):

        source_base_path = os.path.join(datadir, str(i), 'trajs')

        if os.path.exists(source_base_path):

            logger.info("Copying trajectory datafiles from " + source_base_path)

            # Loop over n_call folders
            for folder in os.listdir(source_base_path):

                traj_path = os.path.join(source_base_path, folder)

                if os.path.isdir(traj_path):

                    # Loop over all CSV files
                    for full_filepath in glob.glob((traj_path + '/*.{}').format('csv')):

                        labelled_data = labelled_trajectory(full_filepath)
                        safe_bool, step_safe_bool_arr = labelled_data.label_data(markov_cost=markov_cost)

                        if safe_bool is not None:

                            # Train Test Split
                            partition = 'train' if (random.uniform(0, 1) > test_split) else 'test'

                            if safe_bool:
                                numfiles[(partition, 'safe')] += 1
                                labelled_data \
                                    .write_labelled_data(os.path.join(destdir[(partition, 'safe')],
                                                                      str(numfiles[(partition, 'safe')]) + '.csv')
                                                         )
                                perc_stepsafe[(partition, 'safe')].append(step_safe_bool_arr.mean())

                            else:
                                numfiles[(partition, 'unsafe')] += 1
                                labelled_data \
                                    .write_labelled_data(os.path.join(destdir[(partition, 'unsafe')],
                                                                      str(numfiles[(partition, 'unsafe')]) + '.csv')
                                                         )
                                perc_stepsafe[(partition, 'unsafe')].append(step_safe_bool_arr.mean())

    for phase, safety_cls in numfiles:

        numfiles_path = os.path.join(destdir[(phase, safety_cls)], 'numfiles.txt')
        with open(numfiles_path, 'w') as f:
            f.write(str(numfiles[(phase, safety_cls)]))
            f.truncate()

        logger.info(str(numfiles[(phase, safety_cls)] - init_numfiles[(phase, safety_cls)])
                    + " files written to "
                    + destdir[(phase, safety_cls)])

        logger.info("Average Safe Step Percentage(" + phase + ", " + safety_cls + "): " +
                    str(np.mean(perc_stepsafe[(phase, safety_cls)])))

        logger.info("Stdev Safe Step Percentage(" + phase + ", " + safety_cls + "): " +
                    str(np.std(perc_stepsafe[(phase, safety_cls)])))

        logger.info("Median Safe Step Percentage(" + phase + ", " + safety_cls + "): " +
                    str(np.median(perc_stepsafe[(phase, safety_cls)])))

        logger.info("Max Safe Step Percentage(" + phase + ", " + safety_cls + "): " +
                    str(np.max(perc_stepsafe[(phase, safety_cls)])))

        logger.info("Min Safe Step Percentage(" + phase + ", " + safety_cls + "): " +
                    str(np.min(perc_stepsafe[(phase, safety_cls)])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-datadir', type=str, required=True,
                        help='Source directory storing the trajectory data')
    parser.add_argument('-writedir', type=str, required=True,
                        help='Destination directory to write training and test dataset')
    parser.add_argument('-startseed', type=int, required=True,
                        help='Starting seed number of the subdirectory storing trajectory data')
    parser.add_argument('-endseed', type=int, required=True,
                        help='Ending seed number of the subdirectory storing trajectory data')
    parser.add_argument('-testsplit', type=float, default=0.1,
                        help='Split proportion for test dataset (default: 0.1')
    parser.add_argument('-markov_cost', action='store_true',
                        help='Use original Markovian cost for evaluation of trajectory safety'
                        )
    parser.add_argument('-logdir', type=str, default='log',
                        help='Directory to which results will be logged (default: ./log)'
                        )
    args = parser.parse_args()

    main(args.datadir, args.writedir, args.startseed, args.endseed, args.testsplit, args.markov_cost, args.logdir)

    # print("Training completed")
    sys.exit(0)
