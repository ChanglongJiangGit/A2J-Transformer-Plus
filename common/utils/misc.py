# Copyright (c) 2020 Graz University of Technology All rights reserved.

import torch
import torch.distributed as dist
from torch import Tensor
from typing import Optional, List
import numpy as np
from config import cfg
from scipy.optimize import linear_sum_assignment

# needed due to empty tensor bug in pytorch and torchvision 0.5
import torchvision



def get_root_rel_from_parent_rel_depths(dep):
    joint_recon_order = [3, 2, 1, 0,
                         7, 6, 5, 4,
                         11, 10, 9, 8,
                         15, 14, 13, 12,
                         19, 18, 17, 16]

    dep_root = []
    for j in range(5):
        for i in range(4):
            if i == 0:
                dep_root.append(dep[joint_recon_order[j*4+i]])
            else:
                new_dep = dep[joint_recon_order[j*4+i]] + dep_root[-1]
                dep_root.append(new_dep)

    dep_root_reorder = np.array([dep_root[i] for i in joint_recon_order]+[0])
    return dep_root_reorder

def my_print(string, f=None):
    print(string)
    if f is not None:
        f.write(string+'\n')
