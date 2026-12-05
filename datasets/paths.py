import os
from pathlib import Path as PathLib

class Path(object):
    @staticmethod
    def db_root_dir(dataset):
        path_map = {
            'isic2018': './data/isic2018',
            'cvc': './data/cvc',
            'covid': './data/covid',
            'chaos': './data/chaos/CHAOS_Train_Sets/Train_Sets/CT',
            'acdc': './data/ACDC',
            'kvasir': './data/kvasir',
        }
        if dataset in path_map:
            return path_map[dataset]
        else:
            print(f'Dataset {dataset} not available.')
            raise NotImplementedError