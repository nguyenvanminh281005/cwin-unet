import torch
import numpy as np
import os
from collections import OrderedDict
import logging
import shutil
import subprocess
import sys

def create_exp_dir(path, desc='Experiment dir: {}'):
    if not os.path.exists(path):
        os.makedirs(path)
    print(desc.format(path))

def convert_state_dict(state_dict):
    """Converts a state dict saved from a dataParallel module to normal
       module state_dict inplace :param state_dict is the loaded DataParallel model_state
    """

    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:]
        new_state_dict[name] = v
    return new_state_dict

def get_logger(log_dir):
    create_exp_dir(log_dir)
    log_format = '%(asctime)s %(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format=log_format, datefmt='%m/%d %I:%M:%S %p')
    fh = logging.FileHandler(os.path.join(log_dir, 'run.log'))
    fh.setFormatter(logging.Formatter(log_format))
    logger = logging.getLogger('Nas Seg')
    logger.addHandler(fh)
    return logger

def save_checkpoint(state, is_best, save):
    filename = os.path.join(save, 'checkpoint.pth.tar')
    torch.save(state, filename)
    if is_best:
        best_filename = os.path.join(save, 'model_best.pth.tar')
        shutil.copyfile(filename, best_filename)

def get_gpus_memory_info():
    """Get the maximum free usage memory of gpu"""
    rst = subprocess.run('nvidia-smi -q -d Memory',stdout=subprocess.PIPE, shell=True).stdout.decode('utf-8')
    rst = rst.strip().split('\n')
    memory_available = [int(line.split(':')[1].split(' ')[1]) for line in rst if 'Free' in line][::2]
    id = int(np.argmax(memory_available))
    return id, memory_available

def calc_parameters_count(model):
    return np.sum(np.prod(v.size()) for v in model.parameters())/1e6

def calc_parameters_count_detailed(model):
    """
    Tính chi tiết số parameters của model, bao gồm cả trainable và non-trainable
    Returns: (total_params_M, trainable_params_M, non_trainable_params_M, detailed_dict)
    M = millions (triệu) parameters
    """
    # Unwrap DataParallel if needed
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    
    total_params = 0
    trainable_params = 0
    non_trainable_params = 0
    
    # Dictionary to store parameters by module
    module_params = {}
    
    for name, parameter in model.named_parameters():
        param_count = parameter.numel()
        total_params += param_count
        
        if parameter.requires_grad:
            trainable_params += param_count
        else:
            non_trainable_params += param_count
        
        # Group by module type
        module_type = name.split('.')[0]
        if module_type not in module_params:
            module_params[module_type] = 0
        module_params[module_type] += param_count
    
    total_m = total_params / 1e6
    trainable_m = trainable_params / 1e6
    non_trainable_m = non_trainable_params / 1e6
    
    # Convert module params to millions
    module_params_m = {k: v/1e6 for k, v in module_params.items()}
    
    return total_m, trainable_m, non_trainable_m, module_params_m

def print_parameters_summary(model, logger=None):
    """
    In ra bảng tổng kết chi tiết về parameters của model
    """
    total_m, trainable_m, non_trainable_m, module_params_m = calc_parameters_count_detailed(model)
    
    summary = []
    summary.append("="*80)
    summary.append("MODEL PARAMETERS SUMMARY")
    summary.append("="*80)
    summary.append(f"Total Parameters:        {total_m:.6f} M ({total_m*1e6:,.0f} params)")
    summary.append(f"Trainable Parameters:    {trainable_m:.6f} M ({trainable_m*1e6:,.0f} params)")
    summary.append(f"Non-trainable Parameters: {non_trainable_m:.6f} M ({non_trainable_m*1e6:,.0f} params)")
    summary.append("-"*80)
    summary.append("Parameters by Module:")
    summary.append("-"*80)
    
    # Sort modules by parameter count
    sorted_modules = sorted(module_params_m.items(), key=lambda x: x[1], reverse=True)
    for module_name, param_m in sorted_modules:
        summary.append(f"  {module_name:30s}: {param_m:10.6f} M ({param_m*1e6:12,.0f} params)")
    summary.append("="*80)
    
    # Print to console and logger
    for line in summary:
        print(line)
        if logger is not None:
            logger.info(line)
    
    return total_m, trainable_m, non_trainable_m

if __name__=="__main__":
    get_gpus_memory_info()